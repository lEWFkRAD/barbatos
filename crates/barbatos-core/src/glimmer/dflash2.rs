//! One pending anchor per lane. Commit only anchor + accepted taps to the draft ring.
use std::ffi::c_void;
pub const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
pub fn adaptive_draft_k(b: usize, rate: f64) -> usize {
    if !(1..=32).contains(&b) || !(0.25..=1.).contains(&rate) {
        return 0;
    }
    let cap = match b {
        1 => 15,
        2..=4 => 10,
        5..=8 => 6,
        9..=16 => 4,
        _ => 3,
    };
    if rate >= 0.8 {
        cap
    } else if rate >= 0.55 {
        cap - 1
    } else {
        cap / 2
    }
}
pub fn plan(b: usize, rate: f64, max_verify_rows: usize) -> Option<usize> {
    if !(1..=32).contains(&b) || max_verify_rows < b {
        return None;
    }
    Some(adaptive_draft_k(b, rate).min(max_verify_rows / b - 1))
}
#[derive(Debug, PartialEq)]
pub struct Verdict {
    pub accepted: usize,
    pub pending: u32,
}
impl Verdict {
    /// Logical rollback from end of verified rows. Target ring overwrites must be staged by caller.
    pub fn rollback(&self, end: usize, k: usize) -> Option<usize> {
        if k > 15 || self.accepted > k || end <= k {
            return None;
        }
        Some(end - (k - self.accepted))
    }
}
pub fn greedy(d: &[u32], target: &[u32]) -> Option<Verdict> {
    if d.len() > 15 || target.len() != d.len() + 1 || d.iter().chain(target).any(|&i| i >= 202048) {
        return None;
    }
    let accepted = d.iter().zip(target).take_while(|(a, b)| a == b).count();
    Some(Verdict {
        accepted,
        pending: target[accepted],
    })
}
fn mass(p: &[f64]) -> Option<f64> {
    let s = p.iter().sum::<f64>();
    (s.is_finite() && s > 0. && p.iter().all(|&x| x >= 0.)).then_some(s)
}
fn draw(p: &[f64], u: f64) -> Option<u32> {
    let threshold = u * mass(p)?;
    let mut sum = 0.;
    let mut last = None;
    for (i, &x) in p.iter().enumerate() {
        if x > 0. {
            last = Some(i as u32);
            sum += x;
            if sum > threshold {
                break;
            }
        }
    }
    last
}
/// Supply actual proposal masses (one-hot for deterministic CUDA IDs), target
/// masses after all sampler transforms, K independent uniforms and a fresh bonus/residual uniform.
pub fn sampled(d: &[u32], q: &[&[f64]], p: &[&[f64]], u: &[f64]) -> Option<Verdict> {
    let k = d.len();
    if k > 15
        || q.len() != k
        || p.len() != k + 1
        || u.len() != k + 1
        || u.iter().any(|v| !(0.0..1.0).contains(v))
    {
        return None;
    }
    let n = p[0].len();
    if n > 202048 || p.iter().chain(q).any(|row| row.len() != n) {
        return None;
    }
    for (i, &id) in d.iter().enumerate() {
        let x = id as usize;
        let a = mass(p[i])?;
        let b = mass(q[i])?;
        let proposal = *q[i].get(x)? / b;
        if proposal <= 0. {
            return None;
        }
        if u[i] * proposal >= p[i][x] / a {
            let residual: Vec<_> = p[i]
                .iter()
                .zip(q[i])
                .map(|(&v, &w)| (v / a - w / b).max(0.))
                .collect();
            return Some(Verdict {
                accepted: i,
                pending: draw(&residual, u[k])?,
            });
        }
    }
    Some(Verdict {
        accepted: k,
        pending: draw(p[k], u[k])?,
    })
}
type Ptr = *mut c_void;
unsafe extern "C" {
    fn cudaStreamBeginCapture(s: Ptr, mode: i32) -> i32;
    fn cudaStreamEndCapture(s: Ptr, g: *mut Ptr) -> i32;
    fn cudaGraphInstantiateWithFlags(e: *mut Ptr, g: Ptr, flags: u64) -> i32;
    fn cudaGraphDestroy(g: Ptr) -> i32;
    fn cudaGraphExecDestroy(e: Ptr) -> i32;
    fn cudaGraphLaunch(e: Ptr, s: Ptr) -> i32;
    fn barbatos_glimmer_df2_forward(d: *const c_void, b: i32, k: i32, s: Ptr) -> i32;
    pub fn barbatos_glimmer_df2_commit(
        d: *const c_void,
        n: i32,
        taps: *const f32,
        pairs: *const i32,
        s: Ptr,
    ) -> i32;
    pub fn barbatos_glimmer_df2_workspace_bytes(b: i32) -> usize;
}
pub struct GlimmerDflash2Runtime {
    exec: Ptr,
    stream: Ptr,
    pub shape: (usize, usize),
}
impl GlimmerDflash2Runtime {
    /// # Safety
    /// Pass a valid host GdfDescriptor and idle non-default stream. Keep stream and all device allocations stable through final replay completion. Recapture on pointer, scale or shape changes.
    pub unsafe fn capture(d: *const c_void, b: usize, k: usize, s: Ptr) -> Result<Self, i32> {
        unsafe {
            if d.is_null() || s.is_null() || !(1..=32).contains(&b) || !(1..=15).contains(&k) {
                return Err(1);
            }
            let mut graph = std::ptr::null_mut();
            let mut exec = std::ptr::null_mut();
            let begin = cudaStreamBeginCapture(s, 1);
            if begin != 0 {
                return Err(begin);
            }
            let f = barbatos_glimmer_df2_forward(d, b as i32, k as i32, s);
            let end = cudaStreamEndCapture(s, &mut graph);
            if end != 0 || f != 0 {
                if !graph.is_null() {
                    cudaGraphDestroy(graph);
                }
                return Err(if f != 0 { f } else { end });
            }
            let rc = cudaGraphInstantiateWithFlags(&mut exec, graph, 0);
            cudaGraphDestroy(graph);
            if rc != 0 {
                return Err(rc);
            }
            Ok(Self {
                exec,
                stream: s,
                shape: (b, k),
            })
        }
    }
    /// # Safety
    /// Update device anchors and positions on this stream first; retain capture invariants.
    pub unsafe fn replay(&mut self) -> Result<(), i32> {
        let rc = unsafe { cudaGraphLaunch(self.exec, self.stream) };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }
}
impl Drop for GlimmerDflash2Runtime {
    fn drop(&mut self) {
        unsafe {
            cudaGraphExecDestroy(self.exec);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn policy() {
        for (b, k) in [(1, 15), (16, 4), (32, 3)] {
            assert_eq!(adaptive_draft_k(b, 0.9), k);
            assert_eq!(adaptive_draft_k(b, 0.6), k - 1)
        }
    }
    #[test]
    fn backoff() {
        for x in [0., 0.24, f64::NAN, 1.1] {
            assert_eq!(plan(16, x, 128), Some(0))
        }
    }
    #[test]
    fn budget() {
        for b in 1..=32 {
            for n in 0..=512 {
                assert_eq!(
                    plan(b, 1., n).map(|k| b * (k + 1) <= n),
                    (n >= b).then_some(true)
                )
            }
        }
    }
    #[test]
    fn invalid_batch() {
        assert_eq!(plan(0, 1., 4), None);
        assert_eq!(plan(33, 1., 512), None)
    }
    #[test]
    fn all_prefixes() {
        for k in 0..=15 {
            for i in 0..=k {
                let mut p = vec![1; k + 1];
                p[i] = 2;
                let v = greedy(&vec![1; k], &p).unwrap();
                assert_eq!(
                    v,
                    Verdict {
                        accepted: i,
                        pending: 2
                    }
                );
                assert_eq!(v.rollback(2047 + k + 1, k), Some(2048 + i))
            }
        }
    }
    #[test]
    fn rollback_guard() {
        let v = greedy(&[1], &[1, 2]).unwrap();
        assert_eq!(v.rollback(1, 1), None);
        assert_eq!(v.rollback(2, 0), None)
    }
    #[test]
    fn malformed() {
        assert!(greedy(&[1], &[1]).is_none());
        assert!(greedy(&[], &[202048]).is_none())
    }
    #[test]
    fn rejection() {
        assert_eq!(
            sampled(&[0], &[&[3., 1.]], &[&[1., 3.], &[1., 0.]], &[0.5, 0.]),
            Some(Verdict {
                accepted: 0,
                pending: 1
            })
        )
    }
    #[test]
    fn bonus() {
        assert_eq!(
            sampled(&[0], &[&[1., 0.]], &[&[1., 0.], &[1., 4.]], &[0.99, 0.5]),
            Some(Verdict {
                accepted: 1,
                pending: 1
            })
        )
    }
    #[test]
    fn zero_mass() {
        assert!(sampled(&[], &[], &[&[0.]], &[0.]).is_none());
        assert!(sampled(&[0], &[&[0., 1.]], &[&[1., 1.][..]; 2], &[0., 0.]).is_none())
    }
    #[test]
    fn deterministic_residual() {
        for (i, id) in [1, 2, 2, 2].iter().enumerate() {
            assert_eq!(
                sampled(
                    &[0],
                    &[&[1., 0., 0.]],
                    &[&[0., 1., 3.][..]; 2],
                    &[0., i as f64 / 4.]
                )
                .unwrap()
                .pending,
                *id
            )
        }
    }
}
