//! Only the slot-independent DFlash2 drafter bank. Legacy mode keeps the
//! existing victim predicate and no recency storage. The order vector is
//! oldest first, preallocated once, and never needs a timestamp or rollover.
use std::collections::HashMap;

type Key = (usize, usize, bool, u8);

pub(super) struct DraftCache<V, const N: usize> {
    entries: HashMap<Key, V>,
    order: Option<Vec<Key>>,
}

impl<V, const N: usize> DraftCache<V, N> {
    pub(super) fn new(lru: bool) -> Self {
        Self {
            entries: HashMap::new(),
            order: lru.then(|| Vec::with_capacity(N)),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        if let Some(order) = &mut self.order {
            order.clear();
        }
    }

    pub(super) fn retain(&mut self, mut pred: impl FnMut(&Key) -> bool) {
        self.entries.retain(|k, _| pred(k));
        if let Some(order) = &mut self.order {
            order.retain(|k| self.entries.contains_key(k));
        }
    }

    /// Launch first. Failed graph launches must not count as successful reuse.
    #[inline]
    pub(super) fn try_hit<E>(
        &mut self,
        key: Key,
        run: impl FnOnce(&V) -> Result<(), E>,
    ) -> Result<bool, E> {
        let Some(graph) = self.entries.get(&key) else {
            return Ok(false);
        };
        run(graph)?;
        if let Some(order) = &mut self.order {
            let i = order
                .iter()
                .position(|&k| k == key)
                .expect("missing draft cache entry");
            order[i..].rotate_left(1);
        }
        Ok(true)
    }

    /// LRU updates only after launch submission succeeds. The graph is already
    /// instantiated here. Legacy mode retains its original evict-before-launch order.
    pub(super) fn admit<E>(
        &mut self,
        key: Key,
        graph: V,
        legacy_evict: impl FnOnce(&mut HashMap<Key, V>, usize),
        run: impl FnOnce(&V) -> Result<(), E>,
    ) -> Result<(), E> {
        if N == 0 {
            return run(&graph);
        }
        if let Some(order) = &mut self.order {
            run(&graph)?;
            if let Some(i) = order.iter().position(|&k| k == key) {
                order.remove(i);
            } else if order.len() == N {
                let oldest = order.remove(0);
                self.entries.remove(&oldest);
            }
            order.push(key);
        } else {
            if !self.entries.contains_key(&key) {
                legacy_evict(&mut self.entries, N);
            }
            run(&graph)?;
        }
        self.entries.insert(key, graph);
        debug_assert!(self
            .order
            .as_ref()
            .is_none_or(|o| o.len() == self.entries.len()));
        debug_assert!(self.entries.len() <= N);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ok(_: &usize) -> Result<(), ()> {
        Ok(())
    }
    fn never(_: &mut HashMap<Key, usize>, _: usize) {
        panic!("legacy eviction in LRU")
    }
    const A: Key = (1, 7, true, 0);
    const B: Key = (1, 1, true, 0);
    const C: Key = (1, 1, false, 0);

    #[test]
    fn mixed_widths_head_depth_and_reinsert() {
        let mut c = DraftCache::<_, 2>::new(true);
        c.admit(A, 1, never, ok).unwrap();
        c.admit(B, 2, never, ok).unwrap();
        assert!(c.try_hit(A, ok).unwrap());
        c.admit(C, 3, never, ok).unwrap();
        assert!(!c.try_hit(B, ok).unwrap());
        c.admit(A, 4, never, ok).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.entries[&A], 4);
        c.admit((16, 1, true, 0), 5, never, ok).unwrap();
        assert!(!c.try_hit(C, ok).unwrap());
        c.clear();
        assert_eq!(c.len(), 0);
        assert!(c.order.as_ref().unwrap().is_empty());
        c.admit(C, 9, never, ok).unwrap();
        assert!(c.try_hit(C, ok).unwrap());
    }
    #[test]
    fn failed_launch_is_not_a_touch_or_fill() {
        let mut c = DraftCache::<_, 2>::new(true);
        c.admit(A, 1, never, ok).unwrap();
        c.admit(B, 2, never, ok).unwrap();
        assert!(c.try_hit(A, |_| Err(())).is_err());
        assert!(c.admit(A, 3, never, |_| Err(())).is_err());
        assert_eq!(c.entries[&A], 1);
        assert!(c.admit(C, 4, never, |_| Err(())).is_err());
        assert_eq!(c.order.as_deref(), Some(&[A, B][..]));
        assert_eq!(c.len(), 2);
        assert!(!c.try_hit(C, ok).unwrap());
        c.admit(C, 5, never, ok).unwrap();
        assert_eq!(c.order.as_deref(), Some(&[B, C][..]));
        assert!(!c.try_hit(A, ok).unwrap());
        assert!(c.try_hit(B, ok).unwrap());
    }
    #[test]
    fn zero_capacity_runs_but_does_not_keep_graphs() {
        let mut c = DraftCache::<_, 0>::new(true);
        let mut n = 0;
        c.admit(A, 1, never, |_| {
            n += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!((n, c.len()), (1, 0));
        assert!(!c.try_hit(A, ok).unwrap());
    }
    #[test]
    fn disabled_keeps_legacy_victim() {
        let mut c = DraftCache::<_, 2>::new(false);
        for k in [A, B, C] {
            c.admit(
                k,
                1,
                |map, cap| {
                    if map.len() == cap {
                        map.remove(&B);
                    }
                },
                ok,
            )
            .unwrap();
        }
        assert!(c.order.is_none());
        assert!(c.try_hit(A, ok).unwrap());
        assert!(!c.try_hit(B, ok).unwrap());
        assert!(c.try_hit(C, ok).unwrap());
    }
    #[test]
    fn bounded_under_repeated_neural_sub_batches() {
        let mut c = DraftCache::<_, 24>::new(true);
        let addr = c.order.as_ref().unwrap().as_ptr();
        let mut recent = Vec::new();
        for i in 0..10000usize {
            let k = (1 + i % 8, 1 + (i / 11) % 3, i % 5 != 0, (i % 4) as u8);
            let hit = c.try_hit(k, ok).unwrap();
            assert_eq!(hit, recent.contains(&k));
            if !hit {
                c.admit(k, i, never, ok).unwrap();
            }
            recent.retain(|v| *v != k);
            recent.insert(0, k);
            recent.truncate(24);
            assert_eq!(c.len(), recent.len());
            let o = c.order.as_ref().unwrap();
            assert_eq!(addr, o.as_ptr());
            assert!(o.iter().rev().eq(recent.iter()));
        }
    }
}
