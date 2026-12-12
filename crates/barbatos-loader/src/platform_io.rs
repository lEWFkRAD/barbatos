//! OS-portable positional file I/O (`read_exact_at`) and read-only memory mapping (`MmapRegion`).
//!
//! - On Unix (`linux`, `macos`, etc.): uses `FileExt::read_exact_at` and POSIX `mmap`/`madvise`/`munmap`.
//! - On Windows: loops over `std::os::windows::fs::FileExt::seek_read` for exact positional reads
//!   and maps read-only sections via Win32 `CreateFileMappingW`/`MapViewOfFile` (the requested offset
//!   is aligned down to the system allocation granularity, as `MapViewOfFile` requires).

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
    // On Windows the mapped view can start before `ptr` (the requested section starts at
    // `view_base + delta`); `Drop` must unmap the view base and close the mapping handle.
    #[cfg(windows)]
    view_base: *const u8,
    #[cfg(windows)]
    mapping: std::os::windows::raw::HANDLE,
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
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            use std::os::windows::io::AsRawHandle;
            use std::os::windows::raw::HANDLE;

            // x86_64 layout of the Win32 `SYSTEM_INFO` struct; only the last field matters here.
            #[repr(C)]
            struct SystemInfo {
                w_processor_architecture: u16,
                w_reserved: u16,
                dw_page_size: u32,
                lp_minimum_application_address: *mut c_void,
                lp_maximum_application_address: *mut c_void,
                dw_active_processor_mask: usize,
                dw_number_of_processors: u32,
                dw_processor_type: u32,
                dw_allocation_granularity: u32,
                w_processor_level: u16,
                w_processor_revision: u16,
            }

            extern "C" {
                fn CreateFileMappingW(
                    h_file: HANDLE,
                    lp_attributes: *const c_void,
                    dw_protect: u32,
                    dw_max_size_high: u32,
                    dw_max_size_low: u32,
                    lp_name: *const u16,
                ) -> HANDLE;
                fn MapViewOfFile(
                    h_mapping: HANDLE,
                    dw_desired_access: u32,
                    dw_file_offset_high: u32,
                    dw_file_offset_low: u32,
                    dw_number_of_bytes: usize,
                ) -> *mut c_void;
                fn CloseHandle(h_object: HANDLE) -> i32;
                fn GetSystemInfo(lp_system_info: *mut SystemInfo);
            }

            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            // Keep the same sanity guards as the Unix arm: reject a zero-length or overflowing request.
            if bytes == 0 || offset.checked_add(bytes).is_none() {
                return None;
            }
            let Ok(len) = usize::try_from(bytes) else {
                return None;
            };
            let Ok(end) = usize::try_from(offset + bytes) else {
                return None;
            };

            // Query the system allocation granularity; `MapViewOfFile` offsets must be a multiple
            // of it (typically 64 KiB, not the 4 KiB page size). Fall back to 64 KiB if unknown.
            let mut si = SystemInfo {
                w_processor_architecture: 0,
                w_reserved: 0,
                dw_page_size: 0,
                lp_minimum_application_address: std::ptr::null_mut(),
                lp_maximum_application_address: std::ptr::null_mut(),
                dw_active_processor_mask: 0,
                dw_number_of_processors: 0,
                dw_processor_type: 0,
                dw_allocation_granularity: 0,
                w_processor_level: 0,
                w_processor_revision: 0,
            };
            unsafe { GetSystemInfo(&mut si) };
            let granularity = if si.dw_allocation_granularity > 0 {
                si.dw_allocation_granularity as u64
            } else {
                65536u64
            };

            // Align the requested offset down to the allocation granularity and map from there.
            let aligned_offset = (offset / granularity) * granularity;
            let delta = offset - aligned_offset;
            let map_len = (end - aligned_offset as usize) as u64;
            let Ok(map_len_usize) = usize::try_from(map_len) else {
                return None;
            };

            let handle = file.as_raw_handle();
            if handle.is_null() {
                return None;
            }

            // Map the WHOLE FILE so the view is valid for any in-range section offset.
            let Ok(file_len) = file.metadata().and_then(|m| Ok(m.len())) else {
                return None;
            };
            let max_high = ((file_len >> 32) & 0xffff_ffff) as u32;
            let max_low = (file_len & 0xffff_ffff) as u32;
            let mapping = unsafe {
                CreateFileMappingW(
                    handle,
                    std::ptr::null(),
                    PAGE_READONLY,
                    max_high,
                    max_low,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return None;
            }

            // Offset the view by the (granularity-aligned) start; split into high/low DWORDs.
            let off_high = ((aligned_offset >> 32) & 0xffff_ffff) as u32;
            let off_low = (aligned_offset & 0xffff_ffff) as u32;
            let view_base =
                unsafe { MapViewOfFile(mapping, FILE_MAP_READ, off_high, off_low, map_len_usize) };
            if view_base.is_null() {
                unsafe { CloseHandle(mapping) };
                return None;
            }

            Some(Self {
                ptr: unsafe { view_base.cast::<u8>().add(delta as usize) },
                len,
                #[cfg(windows)]
                view_base: view_base as *const u8,
                #[cfg(windows)]
                mapping,
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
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

    pub fn advise_sequential(&self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            const MADV_SEQUENTIAL: i32 = 2;
            unsafe {
                let _ = madvise(self.ptr as *mut std::ffi::c_void, self.len, MADV_SEQUENTIAL);
            }
        }
    }

    pub fn advise_willneed_range(&self, offset: usize, len: usize) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            const MADV_WILLNEED: i32 = 3;
            let clamped = len.min(self.len.saturating_sub(offset));
            if clamped > 0 {
                unsafe {
                    let _ = madvise(
                        self.ptr.add(offset) as *mut std::ffi::c_void,
                        clamped,
                        MADV_WILLNEED,
                    );
                }
            }
        }
    }

    pub fn advise_random(&self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            const MADV_RANDOM: i32 = 1;
            unsafe {
                let _ = madvise(self.ptr as *mut std::ffi::c_void, self.len, MADV_RANDOM);
            }
        }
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
        #[cfg(windows)]
        {
            extern "C" {
                fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
                fn CloseHandle(h_object: std::os::windows::raw::HANDLE) -> i32;
            }
            unsafe {
                // Unmap the VIEW BASE (not `ptr`, which may be `view_base + delta`) and close the mapping.
                UnmapViewOfFile(self.view_base as *const std::ffi::c_void);
                CloseHandle(self.mapping);
            }
        }
    }
}

/// Anonymous RAM buffer (on Unix uses `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` so pages return
/// immediately to the OS on drop and are immune to clean file page-cache eviction by `kswapd`).
pub struct AnonRegion {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    ptr: *mut u8,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    len: usize,
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    buf: Vec<u8>,
}

unsafe impl Send for AnonRegion {}
unsafe impl Sync for AnonRegion {}

impl AnonRegion {
    pub fn alloc(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    length: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
            }
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            const MAP_PRIVATE: i32 = 2;
            #[cfg(target_os = "linux")]
            const MAP_ANONYMOUS: i32 = 0x20;
            #[cfg(target_os = "macos")]
            const MAP_ANONYMOUS: i32 = 0x1000;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr as isize == -1 {
                return None;
            }
            Some(Self {
                ptr: ptr as *mut u8,
                len,
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let mut buf = Vec::new();
            buf.try_reserve_exact(len).ok()?;
            buf.resize(len, 0);
            Some(Self { buf })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            &self.buf
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            &mut self.buf
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Drop for AnonRegion {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
        }
        unsafe {
            munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

/// Returns Linux `MemAvailable` in bytes by reading `/proc/meminfo`, or `None` on non-Linux.
pub fn linux_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
