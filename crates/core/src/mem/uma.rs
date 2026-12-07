use crate::traits::UnifiedBuffer;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_ARENA_SLAB_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub struct UmaSlab {
    ptr: NonNull<u8>,
    len: usize,
    dev_ptr: AtomicU64,
    dmabuf_fd: Option<i32>,
    free_fn: Option<Box<dyn Fn(*mut u8) + Send + Sync>>,
}

unsafe impl Send for UmaSlab {}
unsafe impl Sync for UmaSlab {}

impl UmaSlab {
    /// Allocate aligned anonymous memory suitable for zero-copy UMA streaming (never file-mmap).
    pub fn alloc_anon(bytes: usize) -> Result<Self, String> {
        let len = bytes.max(4096).div_ceil(4096) * 4096;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap anonymous {} bytes failed", len));
        }
        #[cfg(target_os = "linux")]
        if len >= HUGE_PAGE_BYTES {
            unsafe {
                libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
            }
        }
        let nn = NonNull::new(ptr as *mut u8).ok_or("mmap returned null")?;
        Ok(Self {
            ptr: nn,
            len,
            dev_ptr: AtomicU64::new(ptr as u64),
            dmabuf_fd: None,
            free_fn: None,
        })
    }

    /// Wrap externally allocated unified memory (e.g., hipHostMallocMapped / hipHostRegister).
    ///
    /// # Safety
    /// Caller must guarantee `host_ptr` is valid for `len` bytes and stays valid until `free_fn` runs.
    pub unsafe fn from_raw(
        host_ptr: *mut u8,
        dev_ptr: u64,
        len: usize,
        dmabuf_fd: Option<i32>,
        free_fn: Box<dyn Fn(*mut u8) + Send + Sync>,
    ) -> Result<Self, String> {
        let nn = NonNull::new(host_ptr).ok_or("null host_ptr")?;
        Ok(Self {
            ptr: nn,
            len,
            dev_ptr: AtomicU64::new(dev_ptr),
            dmabuf_fd,
            free_fn: Some(free_fn),
        })
    }

    pub fn set_dev_ptr(&self, dev: u64) {
        self.dev_ptr.store(dev, Ordering::Release);
    }
}

type SlabRegisterFn = Box<dyn Fn(*mut u8, usize) -> Result<u64, String> + Send + Sync>;
type SlabUnregisterFn = Box<dyn Fn(*mut u8, usize) + Send + Sync>;

struct ArenaSlab {
    offset: usize,
    len: usize,
    state: AtomicU8, // 0 = unregistered, 1 = registered
    dev_base: AtomicU64,
    lock: Mutex<()>,
}

#[derive(Debug, Clone, Copy)]
pub struct ArenaSlice {
    pub host_ptr: *mut u8,
    pub dev_ptr: u64,
    pub arena_offset: usize,
    pub len: usize,
    pub slab_index: usize,
}

unsafe impl Send for ArenaSlice {}
unsafe impl Sync for ArenaSlice {}

/// Virtual `MAP_NORESERVE | MADV_HUGEPAGE` UMA weight arena partitioned into fixed-size slabs
/// (default `2 GiB`) registered lazily into GPUVM on first touch. Supports optional `/dev/shm`
/// warm-restart backing (`MAP_SHARED`) when enabled.
pub struct LazyUmaArena {
    base: NonNull<u8>,
    reserved_bytes: usize,
    slab_bytes: usize,
    slabs: Vec<ArenaSlab>,
    cursor: Mutex<usize>,
    register_fn: SlabRegisterFn,
    unregister_fn: SlabUnregisterFn,
    shm_path: Option<PathBuf>,
    warm_hit: bool,
    svm_identity: AtomicU8, // 0 = unknown, 1 = verified (dev == host), 2 = non-identity
}

unsafe impl Send for LazyUmaArena {}
unsafe impl Sync for LazyUmaArena {}

impl LazyUmaArena {
    pub fn reserve(
        total_bytes: usize,
        slab_bytes: usize,
        shm_path: Option<&Path>,
        register_fn: SlabRegisterFn,
        unregister_fn: SlabUnregisterFn,
    ) -> Result<Self, String> {
        let slab_align = slab_bytes.max(HUGE_PAGE_BYTES).div_ceil(HUGE_PAGE_BYTES) * HUGE_PAGE_BYTES;
        let reserved = total_bytes.max(HUGE_PAGE_BYTES).div_ceil(HUGE_PAGE_BYTES) * HUGE_PAGE_BYTES;

        let mut warm_hit = false;
        let mut owned_shm: Option<PathBuf> = None;
        let ptr = if let Some(sp) = shm_path {
            use std::os::fd::AsRawFd;
            let existed = sp.exists();
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(sp)
                .map_err(|e| format!("open shm {}: {e}", sp.display()))?;
            let cur_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
            if existed && cur_len == reserved {
                warm_hit = true;
            } else {
                f.set_len(reserved as u64)
                    .map_err(|e| format!("ftruncate shm {}: {e}", sp.display()))?;
            }
            owned_shm = Some(sp.to_path_buf());
            unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    reserved,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    f.as_raw_fd(),
                    0,
                )
            }
        } else {
            unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    reserved,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            }
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!(
                "LazyUmaArena mmap {} bytes failed: {}",
                reserved,
                std::io::Error::last_os_error()
            ));
        }

        #[cfg(target_os = "linux")]
        unsafe {
            // Hint 2 MiB transparent hugepages BEFORE touching/registering pages.
            libc::madvise(ptr, reserved, libc::MADV_HUGEPAGE);
        }

        let nn = NonNull::new(ptr as *mut u8).ok_or("mmap null")?;
        let mut slabs = Vec::new();
        let mut off = 0usize;
        while off < reserved {
            let len = (reserved - off).min(slab_align);
            slabs.push(ArenaSlab {
                offset: off,
                len,
                state: AtomicU8::new(0),
                dev_base: AtomicU64::new(0),
                lock: Mutex::new(()),
            });
            off += len;
        }

        Ok(Self {
            base: nn,
            reserved_bytes: reserved,
            slab_bytes: slab_align,
            slabs,
            cursor: Mutex::new(0),
            register_fn,
            unregister_fn,
            shm_path: owned_shm,
            warm_hit,
            svm_identity: AtomicU8::new(0),
        })
    }

    pub fn base_host_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    pub fn svm_identity_verified(&self) -> bool {
        self.svm_identity.load(Ordering::Acquire) == 1
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn allocated_bytes(&self) -> usize {
        *self.cursor.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    pub fn registered_slabs(&self) -> usize {
        self.slabs
            .iter()
            .filter(|s| s.state.load(Ordering::Acquire) == 1)
            .count()
    }

    pub fn warm_hit(&self) -> bool {
        self.warm_hit
    }

    pub fn shm_path(&self) -> Option<&Path> {
        self.shm_path.as_deref()
    }

    pub fn ensure_slab_registered(&self, slab_idx: usize) -> Result<u64, String> {
        let slab = self
            .slabs
            .get(slab_idx)
            .ok_or_else(|| format!("slab {slab_idx} out of bounds"))?;
        if slab.state.load(Ordering::Acquire) == 1 {
            return Ok(slab.dev_base.load(Ordering::Acquire));
        }
        let _guard = slab.lock.lock().map_err(|_| "slab mutex poisoned")?;
        if slab.state.load(Ordering::Acquire) == 1 {
            return Ok(slab.dev_base.load(Ordering::Acquire));
        }
        let host_ptr = unsafe { self.base.as_ptr().add(slab.offset) };
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(host_ptr as *mut libc::c_void, slab.len, libc::MADV_HUGEPAGE);
        }
        // Fault one byte per 2 MiB page in parallel so Linux promotes each chunk to a 2 MiB THP fast before hipHostRegister.
        if !self.warm_hit {
            use rayon::prelude::*;
            let base_addr = host_ptr as usize;
            let n_pages = slab.len.div_ceil(HUGE_PAGE_BYTES);
            (0..n_pages).into_par_iter().for_each(|i| {
                let p = i * HUGE_PAGE_BYTES;
                if p < slab.len {
                    unsafe {
                        std::ptr::write_volatile((base_addr + p) as *mut u8, 0u8);
                    }
                }
            });
        }
        let dev = (self.register_fn)(host_ptr, slab.len)?;
        let id_flag = if dev == host_ptr as u64 { 1u8 } else { 2u8 };
        let _ = self
            .svm_identity
            .compare_exchange(0, id_flag, Ordering::AcqRel, Ordering::Acquire);
        if id_flag == 2 {
            self.svm_identity.store(2, Ordering::Release);
        }
        slab.dev_base.store(dev, Ordering::Release);
        slab.state.store(1, Ordering::Release);
        Ok(dev)
    }

    /// Reserve slice inside a single slab without faulting or registering the slab yet.
    /// Useful for deferred Stage 2 allocations when `svm_identity_verified()` holds (`dev_ptr == host_ptr`).
    pub fn reserve_slice_deferred(&self, bytes: usize, align: usize) -> Result<ArenaSlice, String> {
        let size = bytes.max(256);
        let align = align.max(256);
        if size > self.slab_bytes {
            return Err(format!(
                "LazyUmaArena allocation {} exceeds slab size {}",
                size, self.slab_bytes
            ));
        }
        let (slab_idx, start, len) = {
            let mut cur = self.cursor.lock().map_err(|_| "arena cursor poisoned")?;
            let mut pos = (*cur).div_ceil(align) * align;
            let mut s_idx = pos / self.slab_bytes;
            if s_idx >= self.slabs.len() {
                return Err(format!(
                    "LazyUmaArena OOM: pos={pos} reserved={}",
                    self.reserved_bytes
                ));
            }
            let slab_end = self.slabs[s_idx].offset + self.slabs[s_idx].len;
            if pos + size > slab_end {
                s_idx += 1;
                if s_idx >= self.slabs.len() {
                    return Err(format!(
                        "LazyUmaArena OOM moving to next slab: need={size} reserved={}",
                        self.reserved_bytes
                    ));
                }
                pos = self.slabs[s_idx].offset.div_ceil(align) * align;
                let next_end = self.slabs[s_idx].offset + self.slabs[s_idx].len;
                if pos + size > next_end {
                    return Err(format!("LazyUmaArena slice {size} does not fit slab {s_idx}"));
                }
            }
            *cur = pos + size;
            (s_idx, pos, size)
        };
        let host_ptr = unsafe { self.base.as_ptr().add(start) };
        let dev_ptr = if self.slabs[slab_idx].state.load(Ordering::Acquire) == 1 {
            let s_dev = self.slabs[slab_idx].dev_base.load(Ordering::Acquire);
            s_dev + (start - self.slabs[slab_idx].offset) as u64
        } else {
            host_ptr as u64
        };
        Ok(ArenaSlice {
            host_ptr,
            dev_ptr,
            arena_offset: start,
            len,
            slab_index: slab_idx,
        })
    }

    pub fn ensure_offset_registered(&self, arena_offset: usize, len: usize) -> Result<u64, String> {
        if len == 0 {
            return Ok(unsafe { self.base.as_ptr().add(arena_offset) as u64 });
        }
        let s0 = arena_offset / self.slab_bytes;
        let s1 = (arena_offset + len - 1) / self.slab_bytes;
        let mut first_dev = 0u64;
        for s in s0..=s1 {
            let dev = self.ensure_slab_registered(s)?;
            if s == s0 {
                first_dev = dev + (arena_offset - self.slabs[s].offset) as u64;
            }
        }
        Ok(first_dev)
    }

    /// Sub-allocate a slice inside a single slab (never straddling a slab boundary) and ensure
    /// that slab is registered into GPUVM.
    pub fn alloc_slice(&self, bytes: usize, align: usize) -> Result<ArenaSlice, String> {
        let mut slice = self.reserve_slice_deferred(bytes, align)?;
        let slab_dev = self.ensure_slab_registered(slice.slab_index)?;
        let in_slab_off = slice.arena_offset - self.slabs[slice.slab_index].offset;
        slice.dev_ptr = slab_dev + in_slab_off as u64;
        Ok(slice)
    }
}

impl Drop for LazyUmaArena {
    fn drop(&mut self) {
        for slab in &self.slabs {
            if slab.state.load(Ordering::Acquire) == 1 {
                let host_ptr = unsafe { self.base.as_ptr().add(slab.offset) };
                (self.unregister_fn)(host_ptr, slab.len);
            }
        }
        unsafe {
            libc::munmap(self.base.as_ptr() as *mut libc::c_void, self.reserved_bytes);
        }
    }
}

impl UnifiedBuffer for UmaSlab {
    fn host_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    fn dev_ptr(&self) -> u64 {
        self.dev_ptr.load(Ordering::Acquire)
    }

    fn len(&self) -> usize {
        self.len
    }

    fn dmabuf_fd(&self) -> Option<i32> {
        self.dmabuf_fd
    }
}

impl Drop for UmaSlab {
    fn drop(&mut self) {
        if let Some(ref f) = self.free_fn {
            f(self.ptr.as_ptr());
        } else {
            unsafe {
                libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Static pre-allocated activation scratchpad (< 256 MiB ceiling) guaranteeing 0 hot-path heap allocs.
pub struct ScratchArena {
    slab: UmaSlab,
    cursor: usize,
}

impl ScratchArena {
    pub const MAX_DEFAULT_BYTES: usize = 256 * 1024 * 1024;

    pub fn new(bytes: usize) -> Result<Self, String> {
        let capped = bytes.clamp(4096, Self::MAX_DEFAULT_BYTES);
        Ok(Self {
            slab: UmaSlab::alloc_anon(capped)?,
            cursor: 0,
        })
    }

    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.slab.len() - self.cursor
    }

    #[inline]
    pub fn alloc_f32(&mut self, count: usize) -> Result<&mut [f32], String> {
        let start = self.cursor.div_ceil(64) * 64;
        let bytes = count * std::mem::size_of::<f32>();
        if start + bytes > self.slab.len() {
            return Err(format!(
                "ScratchArena exhausted: need {} bytes, remaining {}",
                bytes,
                self.slab.len().saturating_sub(start)
            ));
        }
        self.cursor = start + bytes;
        let slice = unsafe {
            std::slice::from_raw_parts_mut(self.slab.host_ptr().add(start) as *mut f32, count)
        };
        Ok(slice)
    }
}
