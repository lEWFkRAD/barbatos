//! Embedding rows of images seen lately, so a follow-up in an image chat does not fetch about
//! 26 MB per picture from the vision sidecar again.
//!
//! One entry per image, not per image list. The key is a SHA-256 over the image and everything
//! else that decides its rows. Requests with the same image share one fetch and one block of
//! rows. A failed fetch is never kept. The lock is only held for map lookups, never during a
//! fetch, a hash or a large free.
//!
//! The sidecar does not say which weights it runs. After changing them behind the same URL,
//! restart this server too.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::{anyhow, bail, Result};
use barbatos_core::glimmer::forward::GlimmerVisionEmbeddings;
use sha2::{Digest, Sha256};
use tokio::sync::watch;

use super::{vision_encode_sidecar, GLIMMER_VISION_HIDDEN, GLIMMER_VISION_MAX_IMAGE_TOKENS};

/// Most bytes of rows kept: 39 pictures of the full 1,024 tokens. Host memory is shared with
/// other services, so this stays at a small part of it.
const MAX_BYTES: usize = 1 << 30;

type ImageKey = [u8; 32];
/// `None` until the fetch has ended.
type FetchState = Option<std::result::Result<GlimmerVisionEmbeddings, Arc<str>>>;

pub(super) struct ImageRowCache {
    max_bytes: usize,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    ready: HashMap<ImageKey, Ready>,
    /// Use counter to key, oldest first.
    by_age: BTreeMap<u64, ImageKey>,
    clock: u64,
    bytes: usize,
    fetching: HashMap<ImageKey, watch::Receiver<FetchState>>,
}

struct Ready {
    rows: GlimmerVisionEmbeddings,
    used: u64,
}

fn row_bytes(rows: &GlimmerVisionEmbeddings) -> usize {
    rows.row_count() * rows.hidden() * std::mem::size_of::<f32>()
}

fn image_key(vision_url: &str, image_b64: &str) -> ImageKey {
    let mut hash = Sha256::new();
    hash.update((vision_url.len() as u64).to_le_bytes());
    hash.update(vision_url);
    hash.update((GLIMMER_VISION_MAX_IMAGE_TOKENS as u64).to_le_bytes());
    hash.update((GLIMMER_VISION_HIDDEN as u64).to_le_bytes());
    hash.update(image_b64);
    hash.finalize().into()
}

impl Inner {
    fn get(&mut self, key: &ImageKey) -> Option<GlimmerVisionEmbeddings> {
        let entry = self.ready.get_mut(key)?;
        self.by_age.remove(&entry.used);
        self.clock += 1;
        entry.used = self.clock;
        self.by_age.insert(self.clock, *key);
        Some(entry.rows.clone())
    }

    fn remove(&mut self, key: &ImageKey) -> Option<Ready> {
        let entry = self.ready.remove(key)?;
        self.by_age.remove(&entry.used);
        self.bytes -= row_bytes(&entry.rows);
        Some(entry)
    }

    /// Returns what had to go, so the caller can free it after unlocking.
    fn put(
        &mut self,
        key: ImageKey,
        rows: GlimmerVisionEmbeddings,
        max_bytes: usize,
    ) -> Vec<Ready> {
        let size = row_bytes(&rows);
        if size > max_bytes {
            return Vec::new();
        }
        let mut gone: Vec<Ready> = self.remove(&key).into_iter().collect();
        while self.bytes + size > max_bytes {
            let Some(oldest) = self.by_age.values().next().copied() else {
                break;
            };
            gone.extend(self.remove(&oldest));
        }
        self.clock += 1;
        self.by_age.insert(self.clock, key);
        self.bytes += size;
        self.ready.insert(
            key,
            Ready {
                rows,
                used: self.clock,
            },
        );
        gone
    }
}

/// The one running fetch of an image. Dropping it early, also in a panic, wakes everyone who
/// waits and lets the next request for this image start a new one.
struct Fetch {
    cache: Arc<ImageRowCache>,
    key: ImageKey,
    state: watch::Sender<FetchState>,
    ended: bool,
}

impl Fetch {
    fn run(mut self, vision_url: &str, image_b64: &str) {
        let result = vision_encode_sidecar(vision_url, image_b64, GLIMMER_VISION_MAX_IMAGE_TOKENS)
            .map_err(|e| Arc::from(e.to_string()));
        self.end(result.as_ref().ok());
        // Last, so that a caller who sees an error and asks again starts a new fetch.
        self.state.send_replace(Some(result));
    }

    /// Keep the rows, if any, and give up the place in `fetching`.
    fn end(&mut self, rows: Option<&GlimmerVisionEmbeddings>) {
        let mut inner = self.cache.lock();
        inner.fetching.remove(&self.key);
        let gone = rows.map(|rows| inner.put(self.key, rows.clone(), self.cache.max_bytes));
        drop(inner);
        drop(gone);
        self.ended = true;
    }
}

impl Drop for Fetch {
    fn drop(&mut self) {
        if !self.ended {
            self.end(None);
        }
    }
}

impl ImageRowCache {
    pub(super) fn new(max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            max_bytes,
            inner: Mutex::default(),
        })
    }

    pub(super) fn shared() -> &'static Arc<Self> {
        static CACHE: std::sync::OnceLock<Arc<ImageRowCache>> = std::sync::OnceLock::new();
        CACHE.get_or_init(|| Self::new(MAX_BYTES))
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Token count of each image and the rows of all of them, in order. `images_b64` must have
    /// passed the inline image checks.
    pub(super) async fn rows(
        self: &Arc<Self>,
        vision_url: &str,
        images_b64: Vec<Arc<str>>,
    ) -> Result<(Vec<usize>, GlimmerVisionEmbeddings)> {
        let url: Arc<str> = Arc::from(vision_url);
        let hash_url = Arc::clone(&url);
        let images = tokio::task::spawn_blocking(move || {
            images_b64
                .into_iter()
                .map(|image| (image_key(&hash_url, &image), image))
                .collect::<Vec<_>>()
        })
        .await?;
        // Take every known image first: fetching an unknown one may push a known one out.
        let known: Vec<_> = {
            let mut inner = self.lock();
            images.iter().map(|(key, _)| inner.get(key)).collect()
        };
        let mut counts = Vec::with_capacity(images.len());
        let mut all: Option<GlimmerVisionEmbeddings> = None;
        for ((key, image), known) in images.into_iter().zip(known) {
            let rows = match known {
                Some(rows) => rows,
                None => self.fetch(&url, key, image).await?,
            };
            counts.push(rows.row_count());
            match all.as_mut() {
                Some(all) => all.append(rows)?,
                None => all = Some(rows),
            }
        }
        let Some(all) = all else {
            bail!("no images to encode");
        };
        Ok((counts, all))
    }

    /// Wait for the rows of one image, starting the fetch unless one is running. The fetch runs
    /// on its own, so a caller that goes away does not stop it for the others.
    async fn fetch(
        self: &Arc<Self>,
        vision_url: &Arc<str>,
        key: ImageKey,
        image_b64: Arc<str>,
    ) -> Result<GlimmerVisionEmbeddings> {
        let mut state = {
            let mut inner = self.lock();
            if let Some(rows) = inner.get(&key) {
                return Ok(rows);
            }
            if let Some(running) = inner.fetching.get(&key) {
                running.clone()
            } else {
                let (sender, receiver) = watch::channel(None);
                inner.fetching.insert(key, receiver.clone());
                let fetch = Fetch {
                    cache: Arc::clone(self),
                    key,
                    state: sender,
                    ended: false,
                };
                let url = Arc::clone(vision_url);
                // Unlock first: if the runtime is stopping, the task is dropped right here.
                drop(inner);
                tokio::task::spawn_blocking(move || fetch.run(&url, &image_b64));
                receiver
            }
        };
        let done = state
            .wait_for(Option::is_some)
            .await
            .map_err(|_| anyhow!("vision sidecar task failed"))?;
        match done.as_ref() {
            Some(Ok(rows)) => Ok(rows.clone()),
            Some(Err(e)) => bail!("{e}"),
            None => bail!("vision sidecar task failed"),
        }
    }
}

#[cfg(test)]
#[path = "image_rows/tests.rs"]
mod tests;
