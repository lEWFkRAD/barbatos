//! OS-portable positional file I/O (`read_exact_at`) and read-only memory mapping (`MmapRegion`).
//!
//! - On Unix (`linux`, `macos`, etc.): uses `FileExt::read_exact_at` and POSIX `mmap`/`madvise`/`munmap`.
//! - On Windows: loops over `std::os::windows::fs::FileExt::seek_read` for exact positional reads
//!   and returns `None` from `MmapRegion::map_section` so callers fall back cleanly to positional I/O.

use std::fs::File;
use std::io;

/// Read `buf.len()` bytes from `file` starting at `offset` without mutating the file cursor.
#[cfg(unix)]
#[inline]
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

/// Read `buf.len()` bytes from `file` starting at `offset` without mutating the file cursor.
#[cfg(windows)]
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer via seek_read",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Read-only memory-mapped file region with random-access hint (`MADV_RANDOM`) on Unix.
pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn map_section(file: &File, offset: u64, bytes: u64) -> Option<Self> {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    length: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MADV_RANDOM: i32 = 1;
            if (offset & 4095) != 0
                || bytes == 0
                || bytes > isize::MAX as u64
                || offset > i64::MAX as u64
                || offset.checked_add(bytes).is_none()
            {
                return None;
            }
            let Ok(len) = usize::try_from(bytes) else {
                return None;
            };
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    offset as i64,
                )
            };
            if ptr as isize == -1 {
                return None;
            }
            unsafe {
                madvise(ptr, len, MADV_RANDOM);
            }
            Some(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = (file, offset, bytes);
            None
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}
