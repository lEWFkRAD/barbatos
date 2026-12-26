//! Copy tensors from a pack into GPU memory with several reader threads.
//!
//! Loading asks for each tensor by name, which checks its size and allocates its place on the GPU.
//! The bytes follow all at once in [`WeightUploads::run`].

use std::fs::File;

use anyhow::{anyhow, bail, ensure, Context, Result};
use barbatos_cuda_sys::{active_device_id, check, ffi, mem_info, CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::bulk_read::{
    read_ranges, BulkReader, PieceSink, ReadRange, PIECE_ALIGN, PIECE_BYTES,
};
use barbatos_loader::{BasaltContainer, ModelPack};

/// Threads that read the pack. Each holds two page-locked buffers of [`PIECE_BYTES`] while it
/// runs, 128 MiB together.
const READERS: usize = 8;

/// Tensors that have a place on the GPU but not their bytes yet.
///
/// The buffers they were queued for must stay alive, and unread, until [`WeightUploads::run`]
/// returns.
#[must_use = "the queued tensors stay empty until run() is called"]
pub(super) struct WeightUploads<'a> {
    pack: &'a BasaltContainer,
    ranges: Vec<ReadRange>,
    /// Device address of each range.
    targets: Vec<u64>,
}

impl<'a> WeightUploads<'a> {
    pub fn new(pack: &'a BasaltContainer) -> Self {
        Self {
            pack,
            ranges: Vec::new(),
            targets: Vec::new(),
        }
    }

    pub fn pack(&self) -> &'a BasaltContainer {
        self.pack
    }

    /// Have tensor `name` copied to `dst`, `offset` bytes in.
    pub fn queue(&mut self, name: &str, dst: &mut DeviceBuf, offset: usize) -> Result<()> {
        let spec = self
            .pack
            .tensor_meta(name)
            .ok_or_else(|| anyhow!("glimmer pack is missing tensor '{name}'"))?;
        let len = usize::try_from(spec.bytes)
            .map_err(|_| anyhow!("glimmer tensor '{name}' size overflows usize"))?;
        let end = offset.checked_add(len);
        if end.is_none_or(|end| end > dst.bytes()) {
            bail!(
                "glimmer tensor '{name}' ({len} B at {offset}) does not fit its {} B buffer",
                dst.bytes()
            );
        }
        self.ranges.push(ReadRange {
            name: name.to_string(),
            file_offset: spec.file_offset,
            len,
        });
        self.targets.push(dst.device_addr() + offset as u64);
        Ok(())
    }

    /// Copy every queued tensor. When this returns `Ok`, all of them are complete on the GPU.
    pub fn run(self) -> Result<()> {
        let direct = copy_ranges(self.pack.file(), &self.ranges, &self.targets)
            .with_context(|| format!("loading weights from {}", self.pack.path().display()))?;
        tracing::info!(
            tensors = self.ranges.len(),
            bytes = self.ranges.iter().map(|r| r.len).sum::<usize>(),
            page_cache = !direct,
            "weights copied to the GPU"
        );
        Ok(())
    }
}

/// Copy each range of `file` to its device address. Returns whether the reads skipped the page
/// cache to the end.
fn copy_ranges(file: &File, ranges: &[ReadRange], targets: &[u64]) -> Result<bool> {
    let reader = BulkReader::for_file(file)?;
    read_ranges(&reader, ranges, READERS, || GpuSink::new(targets))?;
    Ok(reader.direct())
}

/// A page-locked buffer and the stream that copies it to the GPU.
struct Staging {
    stream: CudaStream,
    buf: PinnedBuf,
    /// First aligned byte of `buf`.
    base: usize,
}

impl Staging {
    fn new() -> Result<Self> {
        let buf = PinnedBuf::alloc(PIECE_BYTES + PIECE_ALIGN)
            .context("allocating a page-locked buffer for weights")?;
        let base = buf.as_ptr().align_offset(PIECE_ALIGN);
        ensure!(base < PIECE_ALIGN, "a page-locked buffer cannot be aligned");
        let stream = CudaStream::new()?;
        Ok(Self { stream, buf, base })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        // After an error a copy may still be reading `buf`, which is freed next. A failure of
        // that copy has nobody left to report to: the load has already failed.
        let _ = self.stream.sync();
    }
}

/// Copies from one staging buffer while the next piece is read into the other.
struct GpuSink<'a> {
    targets: &'a [u64],
    staging: [Staging; 2],
    turn: usize,
}

impl<'a> GpuSink<'a> {
    fn new(targets: &'a [u64]) -> Result<Self> {
        // Also makes the engine's device the current one for this thread.
        mem_info(active_device_id()).context("selecting the CUDA device")?;
        Ok(Self {
            targets,
            staging: [Staging::new()?, Staging::new()?],
            turn: 0,
        })
    }
}

impl PieceSink for GpuSink<'_> {
    fn buffer(&mut self) -> Result<&mut [u8]> {
        self.turn ^= 1;
        let s = &mut self.staging[self.turn];
        s.stream.sync()?;
        Ok(&mut s.buf.as_mut_slice()[s.base..s.base + PIECE_BYTES])
    }

    fn take(&mut self, range: usize, at: usize, start: usize, len: usize) -> Result<()> {
        let s = &self.staging[self.turn];
        let src = &s.buf.as_slice()[s.base + start..s.base + start + len];
        // SAFETY: `queue` checked that the range fits its device buffer, which outlives `run`.
        // `src` is not written or freed before its stream has been synced.
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                (self.targets[range] + at as u64) as *mut _,
                src.as_ptr() as *const _,
                len,
                s.stream.raw(),
            )
        })?;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        for s in &self.staging {
            s.stream.sync()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Many small tensors and a few large ones, at offsets no alignment fits, all arrive whole.
    /// The same file cut short is an error, and so is a copy the GPU refuses.
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn tensors_arrive_whole_or_the_load_fails() -> Result<()> {
        let len = 3 * PIECE_BYTES + 4321;
        let data: Vec<u8> = (0..len as u64)
            .map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!("barbatos-upload-{}", std::process::id()));
        std::fs::write(&path, &data)?;
        let file = File::options().read(true).write(true).open(&path)?;
        std::fs::remove_file(&path)?;

        let mut ranges = vec![ReadRange {
            name: "large".into(),
            file_offset: 100,
            len: 2 * PIECE_BYTES + 5000,
        }];
        ranges.extend((0..200).map(|i| ReadRange {
            name: format!("small {i}"),
            file_offset: 2 * PIECE_BYTES as u64 + i * 26_629,
            len: 26_624 + i as usize,
        }));
        ranges.push(ReadRange {
            name: "last".into(),
            file_offset: len as u64 - 7001,
            len: 7001,
        });
        let bufs = ranges
            .iter()
            .map(|r| DeviceBuf::alloc(r.len))
            .collect::<Result<Vec<_>, _>>()?;
        let targets: Vec<u64> = bufs.iter().map(|b| b.device_addr()).collect();
        copy_ranges(&file, &ranges, &targets)?;
        let stream = CudaStream::new()?;
        for (r, buf) in ranges.iter().zip(&bufs) {
            let mut got = vec![0; r.len];
            buf.copy_to_host_async(&mut got, &stream)?;
            stream.sync()?;
            let at = r.file_offset as usize;
            assert!(got == data[at..at + r.len], "'{}' differs", r.name);
        }

        let mut bad = targets.clone();
        // One piece only: an offset from address 0 is taken for host memory and crashes the driver.
        bad[1] = 0;
        let e = copy_ranges(&file, &ranges, &bad).expect_err("copied to address 0");
        assert!(format!("{e:#}").contains("copying 'small 0'"), "{e:#}");

        file.set_len(len as u64 - 1)?;
        let e = copy_ranges(&file, &ranges, &targets).expect_err("read past the end");
        assert!(format!("{e:#}").contains("reading 'last'"), "{e:#}");
        Ok(())
    }
}
