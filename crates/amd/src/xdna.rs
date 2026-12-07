//! Direct Rust /dev/accel/accel0 (amdxdna) DRM driver + DMA-BUF zero-copy bridge.
//! Zero XRT C++ bloat, zero copyleft code; structs match /usr/include/drm/amdxdna_accel.h uAPI.

use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::os::unix::io::{AsRawFd, RawFd};

const DRM_IOCTL_BASE: u64 = b'd' as u64;
const DRM_COMMAND_BASE: u64 = 0x40;

const fn iowr(ty: u64, nr: u64, size: usize) -> libc::Ioctl {
    ((3u64 << 30) | ((size as u64) << 16) | (ty << 8) | nr) as libc::Ioctl
}

const DRM_AMDXDNA_CREATE_HWCTX: u64 = 0;
const DRM_AMDXDNA_DESTROY_HWCTX: u64 = 1;
const DRM_AMDXDNA_CREATE_BO: u64 = 3;
const DRM_AMDXDNA_GET_BO_INFO: u64 = 4;
const DRM_AMDXDNA_SYNC_BO: u64 = 5;
const DRM_AMDXDNA_EXEC_CMD: u64 = 6;
const DRM_AMDXDNA_GET_INFO: u64 = 7;

const DRM_AMDXDNA_QUERY_AIE_VERSION: u32 = 2;
const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = 8;
const DRM_AMDXDNA_QUERY_RESOURCE_INFO: u32 = 12;

const AMDXDNA_BO_SHMEM: u32 = 1;
const DRM_IOCTL_PRIME_HANDLE_TO_FD: u64 = 0x2d;

#[repr(C)]
#[derive(Default)]
struct DrmPrimeHandle {
    handle: u32,
    flags: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaDrmGetInfo {
    param: u32,
    buffer_size: u32,
    buffer: u64,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaAieVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaFwVersion {
    major: u32,
    minor: u32,
    patch: u32,
    build: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaResourceInfo {
    npu_clk_max: u64,
    npu_tops_max: u64,
    npu_task_max: u64,
    npu_tops_curr: u64,
    npu_task_curr: u64,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaQosInfo {
    gops: u32,
    fps: u32,
    dma_bandwidth: u32,
    latency: u32,
    frame_exec_time: u32,
    priority: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaCreateHwctx {
    ext: u64,
    ext_flags: u64,
    qos_p: u64,
    umq_bo: u32,
    log_buf_bo: u32,
    max_opc: u32,
    num_tiles: u32,
    mem_size: u32,
    umq_doorbell: u32,
    handle: u32,
    syncobj_handle: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaDestroyHwctx {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaCreateBo {
    flags: u64,
    vaddr: u64,
    size: u64,
    type_: u32,
    handle: u32,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaGetBoInfo {
    ext: u64,
    ext_flags: u64,
    handle: u32,
    pad: u32,
    map_offset: u64,
    vaddr: u64,
    xdna_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaSyncBo {
    handle: u32,
    direction: u32,
    offset: u64,
    size: u64,
}

#[repr(C)]
#[derive(Default)]
struct AmdxdnaExecCmd {
    ext: u64,
    ext_flags: u64,
    hwctx: u32,
    type_: u32,
    cmd_handles: u64,
    args: u64,
    cmd_count: u32,
    arg_count: u32,
    seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XdnaProbeReport {
    pub device_present: bool,
    pub device_path: String,
    pub aie_version: Option<(u32, u32)>,
    pub fw_version: Option<String>,
    pub npu_tops_max: Option<u64>,
    pub create_bo_ok: bool,
    pub dmabuf_export_ok: bool,
    pub create_hwctx_ok: bool,
    pub create_hwctx_errno: Option<i32>,
    pub cmdline_amd_iommu: Option<String>,
    pub diagnostic: String,
}

pub struct XdnaDevice {
    file: std::fs::File,
}

impl XdnaDevice {
    pub fn open_default() -> Result<Self, String> {
        let path = "/dev/accel/accel0";
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("open {path}: {e}"))?;
        Ok(Self { file })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    pub fn create_shmem_bo(&self, size: usize) -> Result<(u32, u64), String> {
        let mut req = AmdxdnaCreateBo {
            flags: 0,
            vaddr: 0,
            size: size.max(4096) as u64,
            type_: AMDXDNA_BO_SHMEM,
            handle: 0,
        };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO, std::mem::size_of::<AmdxdnaCreateBo>());
        let rc = unsafe { libc::ioctl(self.raw_fd(), ioctl_num, &mut req) };
        if rc != 0 {
            return Err(format!("CREATE_BO errno={}", std::io::Error::last_os_error()));
        }
        let mut info = AmdxdnaGetBoInfo {
            handle: req.handle,
            ..Default::default()
        };
        let info_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO, std::mem::size_of::<AmdxdnaGetBoInfo>());
        let _ = unsafe { libc::ioctl(self.raw_fd(), info_num, &mut info) };
        Ok((req.handle, info.xdna_addr))
    }

    pub fn export_dmabuf_fd(&self, bo_handle: u32) -> Result<RawFd, String> {
        let mut req = DrmPrimeHandle {
            handle: bo_handle,
            flags: libc::O_CLOEXEC as u32 | libc::O_RDWR as u32,
            fd: -1,
        };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_IOCTL_PRIME_HANDLE_TO_FD, std::mem::size_of::<DrmPrimeHandle>());
        let rc = unsafe { libc::ioctl(self.raw_fd(), ioctl_num, &mut req) };
        if rc != 0 || req.fd < 0 {
            return Err(format!("PRIME_HANDLE_TO_FD errno={}", std::io::Error::last_os_error()));
        }
        Ok(req.fd)
    }

    pub fn create_hwctx(&self, num_tiles: u32) -> Result<u32, i32> {
        let qos = AmdxdnaQosInfo {
            priority: 0x200, // AMDXDNA_QOS_NORMAL_PRIORITY
            ..Default::default()
        };
        let mut req = AmdxdnaCreateHwctx {
            qos_p: &qos as *const AmdxdnaQosInfo as u64,
            num_tiles,
            ..Default::default()
        };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_HWCTX, std::mem::size_of::<AmdxdnaCreateHwctx>());
        let rc = unsafe { libc::ioctl(self.raw_fd(), ioctl_num, &mut req) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
        }
        Ok(req.handle)
    }

    pub fn destroy_hwctx(&self, handle: u32) {
        let mut req = AmdxdnaDestroyHwctx { handle, pad: 0 };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_DESTROY_HWCTX, std::mem::size_of::<AmdxdnaDestroyHwctx>());
        unsafe {
            libc::ioctl(self.raw_fd(), ioctl_num, &mut req);
        }
    }

    pub fn sync_bo(&self, handle: u32, to_device: bool, offset: u64, size: u64) -> Result<(), String> {
        let mut req = AmdxdnaSyncBo {
            handle,
            direction: if to_device { 0 } else { 1 },
            offset,
            size,
        };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_SYNC_BO, std::mem::size_of::<AmdxdnaSyncBo>());
        let rc = unsafe { libc::ioctl(self.raw_fd(), ioctl_num, &mut req) };
        if rc != 0 {
            return Err(format!("SYNC_BO errno={}", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    pub fn exec_cmd(&self, hwctx: u32, cmd_handle: u64) -> Result<u64, String> {
        let mut req = AmdxdnaExecCmd {
            hwctx,
            type_: 0,
            cmd_handles: cmd_handle,
            cmd_count: 1,
            ..Default::default()
        };
        let ioctl_num = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_EXEC_CMD, std::mem::size_of::<AmdxdnaExecCmd>());
        let rc = unsafe { libc::ioctl(self.raw_fd(), ioctl_num, &mut req) };
        if rc != 0 {
            return Err(format!("EXEC_CMD errno={}", std::io::Error::last_os_error()));
        }
        Ok(req.seq)
    }
}

/// Non-destructive hardware probe of /dev/accel/accel0 without modifying system config.
pub fn probe_xdna() -> XdnaProbeReport {
    let cmdline = std::fs::read_to_string("/proc/cmdline").ok();
    let iommu_flag = cmdline.as_ref().and_then(|s| {
        s.split_whitespace()
            .find(|tok| tok.starts_with("amd_iommu="))
            .map(|tok| tok.to_string())
    });

    let dev = match XdnaDevice::open_default() {
        Ok(d) => d,
        Err(e) => {
            return XdnaProbeReport {
                device_present: false,
                device_path: "/dev/accel/accel0".into(),
                aie_version: None,
                fw_version: None,
                npu_tops_max: None,
                create_bo_ok: false,
                dmabuf_export_ok: false,
                create_hwctx_ok: false,
                create_hwctx_errno: None,
                cmdline_amd_iommu: iommu_flag,
                diagnostic: format!("XDNA2 unavailable: {e}"),
            };
        }
    };

    let ioctl_info = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, std::mem::size_of::<AmdxdnaDrmGetInfo>());
    let mut aie_ver = AmdxdnaAieVersion::default();
    let mut q_aie = AmdxdnaDrmGetInfo {
        param: DRM_AMDXDNA_QUERY_AIE_VERSION,
        buffer_size: std::mem::size_of::<AmdxdnaAieVersion>() as u32,
        buffer: &mut aie_ver as *mut _ as u64,
    };
    let aie_ok = unsafe { libc::ioctl(dev.raw_fd(), ioctl_info, &mut q_aie) } == 0;

    let mut fw_ver = AmdxdnaFwVersion::default();
    let mut q_fw = AmdxdnaDrmGetInfo {
        param: DRM_AMDXDNA_QUERY_FIRMWARE_VERSION,
        buffer_size: std::mem::size_of::<AmdxdnaFwVersion>() as u32,
        buffer: &mut fw_ver as *mut _ as u64,
    };
    let fw_ok = unsafe { libc::ioctl(dev.raw_fd(), ioctl_info, &mut q_fw) } == 0;

    let mut res = AmdxdnaResourceInfo::default();
    let mut q_res = AmdxdnaDrmGetInfo {
        param: DRM_AMDXDNA_QUERY_RESOURCE_INFO,
        buffer_size: std::mem::size_of::<AmdxdnaResourceInfo>() as u32,
        buffer: &mut res as *mut _ as u64,
    };
    let res_ok = unsafe { libc::ioctl(dev.raw_fd(), ioctl_info, &mut q_res) } == 0;

    let (create_bo_ok, dmabuf_export_ok) = match dev.create_shmem_bo(4096) {
        Ok((bo, _)) => match dev.export_dmabuf_fd(bo) {
            Ok(fd) => {
                unsafe { libc::close(fd) };
                (true, true)
            }
            Err(_) => (true, false),
        },
        Err(_) => (false, false),
    };

    let (create_hwctx_ok, create_hwctx_errno) = match dev.create_hwctx(4) {
        Ok(h) => {
            dev.destroy_hwctx(h);
            (true, None)
        }
        Err(e) => (false, Some(e)),
    };

    let diag = if create_hwctx_ok {
        "XDNA2 hardware context + DMA-BUF ready for co-execution".to_string()
    } else if iommu_flag.as_deref() == Some("amd_iommu=off") {
        format!(
            "XDNA2 CREATE_HWCTX blocked (errno={:?}) likely due to boot cmdline amd_iommu=off; GPU+CPU path active without reboot (requires operator-approved amd_iommu=pt for live NPU HWCTX)",
            create_hwctx_errno
        )
    } else {
        format!("XDNA2 CREATE_HWCTX returned errno={:?}", create_hwctx_errno)
    };

    XdnaProbeReport {
        device_present: true,
        device_path: "/dev/accel/accel0".into(),
        aie_version: if aie_ok { Some((aie_ver.major, aie_ver.minor)) } else { None },
        fw_version: if fw_ok { Some(format!("{}.{}.{}.{}", fw_ver.major, fw_ver.minor, fw_ver.patch, fw_ver.build)) } else { None },
        npu_tops_max: if res_ok { Some(res.npu_tops_max) } else { None },
        create_bo_ok,
        dmabuf_export_ok,
        create_hwctx_ok,
        create_hwctx_errno,
        cmdline_amd_iommu: iommu_flag,
        diagnostic: diag,
    }
}
