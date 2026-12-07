use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Debug, Clone, Copy)]
pub struct IoReadJob {
    pub fd: i32,
    pub file_offset: u64,
    pub dst_ptr: *mut u8,
    pub len: usize,
    /// Minimum bytes required (0 means exact `len`; useful with `O_DIRECT` 4 KiB envelope near EOF).
    pub min_len: usize,
}

unsafe impl Send for IoReadJob {}
unsafe impl Sync for IoReadJob {}

/// Open a file with `O_DIRECT` for zero-page-cache DMA reads, automatically falling back to
/// buffered `File::open` if the underlying filesystem rejects `O_DIRECT`.
pub fn open_direct_or_buffered(path: &Path) -> Result<(File, bool), String> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(f) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            return Ok((f, true));
        }
    }
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    Ok((f, false))
}

/// Raw Linux `io_uring` async batch reader (zero external crate dependencies) with automatic
/// `pread64` fallback when `SYS_io_uring_setup` is unavailable.
pub struct IoUringReader {
    backend: ReaderBackend,
}

enum ReaderBackend {
    Uring(UringState),
    PreadFallback,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoUringSqringOffsets,
    cq_off: IoUringCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    pad: [u64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

struct UringState {
    ring_fd: i32,
    sq_ptr: *mut u8,
    sq_mmap_len: usize,
    cq_ptr: *mut u8,
    cq_mmap_len: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_mmap_len: usize,
    sq_entries: u32,
    sq_mask: u32,
    cq_mask: u32,
    sq_head_off: u32,
    sq_tail_off: u32,
    sq_array_off: u32,
    cq_head_off: u32,
    cq_tail_off: u32,
    cq_cqes_off: u32,
    single_mmap: bool,
}

unsafe impl Send for UringState {}
unsafe impl Sync for UringState {}

const IORING_OFF_SQ_RING: i64 = 0;
const IORING_OFF_CQ_RING: i64 = 0x800_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_OP_READ: u8 = 22;

impl Drop for UringState {
    fn drop(&mut self) {
        unsafe {
            if !self.sqes_ptr.is_null() {
                libc::munmap(self.sqes_ptr as *mut libc::c_void, self.sqes_mmap_len);
            }
            if !self.single_mmap && !self.cq_ptr.is_null() {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_mmap_len);
            }
            if !self.sq_ptr.is_null() {
                libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_mmap_len);
            }
            if self.ring_fd >= 0 {
                libc::close(self.ring_fd);
            }
        }
    }
}

impl UringState {
    fn try_new(entries: u32) -> Result<Self, String> {
        let mut params = IoUringParams::default();
        let fd = unsafe {
            libc::syscall(
                libc::SYS_io_uring_setup,
                entries as libc::c_uint,
                &mut params as *mut IoUringParams,
            )
        };
        if fd < 0 {
            return Err(format!(
                "io_uring_setup failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let ring_fd = fd as i32;
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;

        let sq_sz = params.sq_off.array as usize + params.sq_entries as usize * 4;
        let cq_sz = params.cq_off.cqes as usize
            + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
        let sq_mmap_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };
        let cq_mmap_len = cq_sz;

        let sq_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sq_mmap_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ptr == libc::MAP_FAILED {
            unsafe { libc::close(ring_fd) };
            return Err("io_uring sq mmap failed".into());
        }

        let cq_ptr = if single_mmap {
            sq_ptr
        } else {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    cq_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                )
            };
            if p == libc::MAP_FAILED {
                unsafe {
                    libc::munmap(sq_ptr, sq_mmap_len);
                    libc::close(ring_fd);
                }
                return Err("io_uring cq mmap failed".into());
            }
            p
        };

        let sqes_mmap_len = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();
        let sqes_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sqes_mmap_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            )
        };
        if sqes_ptr == libc::MAP_FAILED {
            unsafe {
                if !single_mmap {
                    libc::munmap(cq_ptr, cq_mmap_len);
                }
                libc::munmap(sq_ptr, sq_mmap_len);
                libc::close(ring_fd);
            }
            return Err("io_uring sqes mmap failed".into());
        }

        let sq_mask = unsafe { *(sq_ptr.cast::<u8>().add(params.sq_off.ring_mask as usize) as *const u32) };
        let cq_mask = unsafe { *(cq_ptr.cast::<u8>().add(params.cq_off.ring_mask as usize) as *const u32) };

        Ok(Self {
            ring_fd,
            sq_ptr: sq_ptr.cast::<u8>(),
            sq_mmap_len,
            cq_ptr: cq_ptr.cast::<u8>(),
            cq_mmap_len,
            sqes_ptr: sqes_ptr.cast::<IoUringSqe>(),
            sqes_mmap_len,
            sq_entries: params.sq_entries,
            sq_mask,
            cq_mask,
            sq_head_off: params.sq_off.head,
            sq_tail_off: params.sq_off.tail,
            sq_array_off: params.sq_off.array,
            cq_head_off: params.cq_off.head,
            cq_tail_off: params.cq_off.tail,
            cq_cqes_off: params.cq_off.cqes,
            single_mmap,
        })
    }

    fn read_batch(&mut self, jobs: &[IoReadJob]) -> Result<(), String> {
        const MAX_CHUNK: usize = 512 * 1024 * 1024; // stay safely under Linux RW_MAX_COUNT (~2 GiB - 4 KiB)
        let mut flat: Vec<IoReadJob> = Vec::with_capacity(jobs.len());
        for &j in jobs {
            if j.len == 0 {
                continue;
            }
            let mut off = 0usize;
            while off < j.len {
                let take = (j.len - off).min(MAX_CHUNK);
                flat.push(IoReadJob {
                    fd: j.fd,
                    file_offset: j.file_offset + off as u64,
                    dst_ptr: unsafe { j.dst_ptr.add(off) },
                    len: take,
                    min_len: if j.min_len == 0 {
                        take
                    } else {
                        j.min_len.saturating_sub(off).min(take)
                    },
                });
                off += take;
            }
        }
        if flat.is_empty() {
            return Ok(());
        }

        let sq_cap = self.sq_entries as usize;
        let sq_head = unsafe { &*(self.sq_ptr.add(self.sq_head_off as usize) as *const AtomicU32) };
        let sq_tail = unsafe { &*(self.sq_ptr.add(self.sq_tail_off as usize) as *const AtomicU32) };
        let cq_head = unsafe { &*(self.cq_ptr.add(self.cq_head_off as usize) as *const AtomicU32) };
        let cq_tail = unsafe { &*(self.cq_ptr.add(self.cq_tail_off as usize) as *const AtomicU32) };
        let sq_array = unsafe { self.sq_ptr.add(self.sq_array_off as usize) as *mut u32 };
        let cqes = unsafe { self.cq_ptr.add(self.cq_cqes_off as usize) as *const IoUringCqe };

        let mut next_submit = 0usize;
        let mut in_flight = 0usize;
        let mut completed = 0usize;
        let total = flat.len();

        while completed < total {
            let mut cur_tail = sq_tail.load(Ordering::Relaxed);
            let cur_head = sq_head.load(Ordering::Acquire);
            let mut submitted_now = 0u32;

            while next_submit < total && (cur_tail.wrapping_sub(cur_head) as usize) < sq_cap {
                let slot = cur_tail & self.sq_mask;
                let job = &flat[next_submit];
                unsafe {
                    *self.sqes_ptr.add(slot as usize) = IoUringSqe {
                        opcode: IORING_OP_READ,
                        flags: 0,
                        ioprio: 0,
                        fd: job.fd,
                        off: job.file_offset,
                        addr: job.dst_ptr as u64,
                        len: job.len as u32,
                        rw_flags: 0,
                        user_data: next_submit as u64,
                        pad: [0; 3],
                    };
                    *sq_array.add(slot as usize) = slot;
                }
                cur_tail = cur_tail.wrapping_add(1);
                submitted_now += 1;
                next_submit += 1;
                in_flight += 1;
            }
            if submitted_now > 0 {
                sq_tail.store(cur_tail, Ordering::Release);
            }

            let min_complete = if in_flight > 0 { 1u32 } else { 0u32 };
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.ring_fd,
                    submitted_now,
                    min_complete,
                    if min_complete > 0 { IORING_ENTER_GETEVENTS } else { 0 },
                    std::ptr::null::<libc::c_void>(),
                    0usize,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(format!("io_uring_enter failed: {err}"));
            }

            let mut c_head = cq_head.load(Ordering::Relaxed);
            let c_tail = cq_tail.load(Ordering::Acquire);
            while c_head != c_tail {
                let cqe = unsafe { *cqes.add((c_head & self.cq_mask) as usize) };
                c_head = c_head.wrapping_add(1);
                in_flight = in_flight.saturating_sub(1);
                completed += 1;
                let idx = cqe.user_data as usize;
                let expected = flat[idx].len;
                let min_req = if flat[idx].min_len == 0 { expected } else { flat[idx].min_len };
                if cqe.res < 0 {
                    return Err(format!(
                        "io_uring READ err={} (job {} off={} len={})",
                        -cqe.res, idx, flat[idx].file_offset, expected
                    ));
                }
                if (cqe.res as usize) < min_req {
                    let done = cqe.res as usize;
                    pread_at_least_raw(
                        flat[idx].fd,
                        flat[idx].file_offset + done as u64,
                        unsafe { std::slice::from_raw_parts_mut(flat[idx].dst_ptr.add(done), expected - done) },
                        min_req - done,
                    )?;
                }
            }
            cq_head.store(c_head, Ordering::Release);
        }
        Ok(())
    }
}

fn pread_at_least_raw(fd: i32, mut offset: u64, dst: &mut [u8], min_req: usize) -> Result<(), String> {
    let mut done = 0usize;
    while done < min_req && done < dst.len() {
        let rc = unsafe {
            libc::pread(
                fd,
                dst[done..].as_mut_ptr() as *mut libc::c_void,
                dst.len() - done,
                offset as libc::off_t,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(format!("pread failed at {offset}: {err}"));
        }
        if rc == 0 {
            if done >= min_req {
                break;
            }
            return Err(format!("unexpected EOF in pread at {offset} (read {done} < {min_req})"));
        }
        let n = rc as usize;
        offset += n as u64;
        done += n;
    }
    Ok(())
}

impl IoUringReader {
    pub fn new(queue_depth: u32) -> Self {
        match UringState::try_new(queue_depth.clamp(16, 1024)) {
            Ok(state) => Self {
                backend: ReaderBackend::Uring(state),
            },
            Err(_) => Self {
                backend: ReaderBackend::PreadFallback,
            },
        }
    }

    pub fn is_uring(&self) -> bool {
        matches!(self.backend, ReaderBackend::Uring(_))
    }

    pub fn read_batch(&mut self, jobs: &[IoReadJob]) -> Result<(), String> {
        match &mut self.backend {
            ReaderBackend::Uring(u) => u.read_batch(jobs),
            ReaderBackend::PreadFallback => {
                for &j in jobs {
                    let min_req = if j.min_len == 0 { j.len } else { j.min_len };
                    let slice = unsafe { std::slice::from_raw_parts_mut(j.dst_ptr, j.len) };
                    pread_at_least_raw(j.fd, j.file_offset, slice, min_req)?;
                }
                Ok(())
            }
        }
    }

    /// Helper to read `file_offset..file_offset+len` using `O_DIRECT`-aligned 4 KiB envelope into
    /// a caller-provided 4 KiB-aligned staging buffer, returning `(payload_start_ptr, dev_skip)`.
    pub fn direct_envelope(file_offset: u64, len: usize) -> (u64, usize, usize) {
        const ALIGN: u64 = 4096;
        let aligned_off = file_offset & !(ALIGN - 1);
        let head_skip = (file_offset - aligned_off) as usize;
        let aligned_len = (head_skip + len).div_ceil(ALIGN as usize) * (ALIGN as usize);
        (aligned_off, head_skip, aligned_len)
    }

    pub fn fd_of(file: &File) -> i32 {
        file.as_raw_fd()
    }
}
