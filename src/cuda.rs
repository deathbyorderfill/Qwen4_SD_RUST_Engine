//! Minimal hand-written CUDA driver API FFI (libcuda.so) + thin safe wrappers. std only.
#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDriverGetVersion(v: *mut c_int) -> CUresult;
    fn cuDeviceGet(d: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, d: CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, d: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, d: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    fn cuCtxSetLimit(limit: c_int, value: usize) -> CUresult;
    fn cuStreamSetAttribute(s: CUstream, attr: c_int, value: *const c_void) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    fn cuModuleGetGlobal_v2(d: *mut CUdeviceptr, bytes: *mut usize, m: CUmodule, name: *const c_char) -> CUresult;
    fn cuFuncSetAttribute(f: CUfunction, attr: c_int, v: c_int) -> CUresult;
    fn cuMemAlloc_v2(p: *mut CUdeviceptr, bytes: usize) -> CUresult;
    fn cuMemFree_v2(p: CUdeviceptr) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult;
    fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, n: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, n: usize, s: CUstream) -> CUresult;
    fn cuMemsetD8_v2(dst: CUdeviceptr, v: u8, n: usize) -> CUresult;
    fn cuMemsetD8Async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: CUstream) -> CUresult;
    fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> CUresult;
    fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    fn cuMemHostRegister_v2(p: *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    fn cuMemHostUnregister(p: *mut c_void) -> CUresult;
    fn cuMemHostGetDevicePointer_v2(d: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult;
    fn cuLaunchKernel(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                      smem: c_uint, s: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
    fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamCreateWithPriority(s: *mut CUstream, flags: c_uint, prio: i32) -> CUresult;
    fn cuLaunchKernelEx(cfg: *const LaunchConfig, f: CUfunction, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
    fn cuStreamBeginCapture_v2(s: CUstream, mode: c_int) -> CUresult;
    fn cuStreamEndCapture(s: CUstream, g: *mut CUgraph) -> CUresult;
    fn cuGraphInstantiateWithFlags(e: *mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult;
    fn cuGraphLaunch(e: CUgraphExec, s: CUstream) -> CUresult;
    fn cuGraphDestroy(g: CUgraph) -> CUresult;
    fn cuStreamSynchronize(s: CUstream) -> CUresult;
    fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    fn cuEventSynchronize(e: CUevent) -> CUresult;
    fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    fn cuEventElapsedTime(ms: *mut f32, a: CUevent, b: CUevent) -> CUresult;
    fn cuGetErrorName(r: CUresult, s: *mut *const c_char) -> CUresult;
    fn cuGetErrorString(r: CUresult, s: *mut *const c_char) -> CUresult;
}

pub mod attr {
    pub const CLOCK_RATE: i32 = 13;
    pub const SM_COUNT: i32 = 16;
    pub const INTEGRATED: i32 = 18;
    pub const L2_CACHE_SIZE: i32 = 38;
    pub const MAX_THREADS_PER_SM: i32 = 39;
    pub const CC_MAJOR: i32 = 75;
    pub const CC_MINOR: i32 = 76;
    pub const MAX_SMEM_PER_SM: i32 = 81;
    pub const PAGEABLE_MEMORY_ACCESS: i32 = 88;
    pub const CONCURRENT_MANAGED_ACCESS: i32 = 89;
    pub const HOST_PTR_FOR_REGISTERED_MEM: i32 = 91;
    pub const MAX_SMEM_PER_BLOCK_OPTIN: i32 = 97;
    pub const HOST_REGISTER_SUPPORTED: i32 = 99;
    pub const PAGEABLE_USES_HOST_PAGE_TABLES: i32 = 100;
    pub const MAX_PERSISTING_L2: i32 = 108;
}
pub const FUNC_ATTR_MAX_DYN_SMEM: i32 = 8;
pub const HOSTREG_READ_ONLY: u32 = 0x08;

#[derive(Debug, Clone)]
pub struct CudaError { pub code: i32, pub what: String }
impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut n: *const c_char = std::ptr::null();
        let mut s: *const c_char = std::ptr::null();
        unsafe { cuGetErrorName(self.code, &mut n); cuGetErrorString(self.code, &mut s); }
        let cs = |p: *const c_char| if p.is_null() { "?".to_string() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
        write!(f, "{} failed: {} ({}) {}", self.what, cs(n), self.code, cs(s))
    }
}
impl std::error::Error for CudaError {}
pub type Result<T> = std::result::Result<T, CudaError>;

#[inline]
fn ck(r: CUresult, what: &str) -> Result<()> {
    if r == 0 { Ok(()) } else { Err(CudaError { code: r, what: what.to_string() }) }
}
pub fn ctx_sync() -> Result<()> { ck(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize") }

pub struct Device { pub dev: CUdevice, pub ctx: CUcontext }
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    pub fn open(ordinal: i32) -> Result<Device> {
        unsafe {
            ck(cuInit(0), "cuInit")?;
            let mut d = 0;
            ck(cuDeviceGet(&mut d, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            ck(cuDevicePrimaryCtxRetain(&mut ctx, d), "cuDevicePrimaryCtxRetain")?;
            ck(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            Ok(Device { dev: d, ctx })
        }
    }
    /// Make this context current on the calling thread.
    pub fn bind(&self) -> Result<()> { unsafe { ck(cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent") } }
    pub fn name(&self) -> String {
        let mut b = [0 as c_char; 256];
        unsafe { cuDeviceGetName(b.as_mut_ptr(), 256, self.dev); CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
    }
    pub fn attr(&self, a: i32) -> i32 { let mut v = -1; unsafe { cuDeviceGetAttribute(&mut v, a, self.dev) }; v }
    pub fn total_mem(&self) -> usize { let mut v = 0; unsafe { cuDeviceTotalMem_v2(&mut v, self.dev) }; v }
    pub fn mem_info(&self) -> (usize, usize) { let (mut f, mut t) = (0, 0); unsafe { cuMemGetInfo_v2(&mut f, &mut t) }; (f, t) }
    pub fn driver_version() -> i32 { let mut v = 0; unsafe { cuDriverGetVersion(&mut v) }; v }
    pub fn sync(&self) -> Result<()> { unsafe { ck(cuCtxSynchronize(), "cuCtxSynchronize") } }
}

/// Device allocation (freed on drop).
pub struct DBuf { pub ptr: CUdeviceptr, pub bytes: usize }
impl DBuf {
    pub fn new(bytes: usize) -> Result<DBuf> {
        let mut p = 0;
        unsafe { ck(cuMemAlloc_v2(&mut p, bytes.max(1)), "cuMemAlloc")? };
        Ok(DBuf { ptr: p, bytes })
    }
    pub fn from_slice<T: Copy>(v: &[T]) -> Result<DBuf> {
        let b = DBuf::new(std::mem::size_of_val(v))?;
        b.upload(v)?;
        Ok(b)
    }
    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(v);
        assert!(n <= self.bytes);
        unsafe { ck(cuMemcpyHtoD_v2(self.ptr, v.as_ptr() as *const c_void, n), "cuMemcpyHtoD") }
    }
    pub fn upload_at(&self, off: usize, v: &[u8]) -> Result<()> {
        assert!(off + v.len() <= self.bytes);
        unsafe { ck(cuMemcpyHtoD_v2(self.ptr + off as u64, v.as_ptr() as *const c_void, v.len()), "cuMemcpyHtoD") }
    }
    pub fn download<T: Copy + Default>(&self, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let b = n * std::mem::size_of::<T>();
        assert!(b <= self.bytes);
        unsafe { ck(cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, self.ptr, b), "cuMemcpyDtoH")? };
        Ok(v)
    }
    pub fn download_at<T: Copy + Default>(&self, off_elems: usize, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let sz = std::mem::size_of::<T>();
        assert!((off_elems + n) * sz <= self.bytes);
        unsafe { ck(cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, self.ptr + (off_elems * sz) as u64, n * sz), "cuMemcpyDtoH")? };
        Ok(v)
    }
    pub fn zero(&self) -> Result<()> { unsafe { ck(cuMemsetD8_v2(self.ptr, 0, self.bytes), "cuMemsetD8") } }
    pub fn zero_range(&self, off: usize, n: usize) -> Result<()> {
        assert!(off + n <= self.bytes);
        unsafe { ck(cuMemsetD8_v2(self.ptr + off as u64, 0, n), "cuMemsetD8") }
    }
}
impl Drop for DBuf { fn drop(&mut self) { unsafe { cuMemFree_v2(self.ptr); } } }

/// Pinned host buffer (staging for uploads).
pub struct Pinned { pub ptr: *mut u8, pub bytes: usize }
impl Pinned {
    pub fn new(bytes: usize) -> Result<Pinned> {
        let mut p = std::ptr::null_mut();
        unsafe { ck(cuMemAllocHost_v2(&mut p, bytes), "cuMemAllocHost")? };
        Ok(Pinned { ptr: p as *mut u8, bytes })
    }
    pub fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) } }
}
impl Drop for Pinned { fn drop(&mut self) { unsafe { cuMemFreeHost(self.ptr as *mut c_void); } } }
pub unsafe fn htod_raw(dst: CUdeviceptr, src: *const u8, n: usize) -> Result<()> {
    ck(cuMemcpyHtoD_v2(dst, src as *const c_void, n), "cuMemcpyHtoD")
}

/// Raw device -> host copy (for weights living inside an arena).
pub unsafe fn dtoh_raw(dst: *mut u8, src: CUdeviceptr, n: usize) -> Result<()> {
    ck(cuMemcpyDtoH_v2(dst as *mut c_void, src, n), "cuMemcpyDtoH")
}

/// Host memory (e.g. an mmapped file range) registered for device access; unregistered on drop.
pub struct HostReg { pub host: *mut c_void, pub dptr: CUdeviceptr, pub bytes: usize }
impl HostReg {
    pub fn new(p: *mut c_void, bytes: usize, flags: u32) -> Result<HostReg> {
        unsafe {
            ck(cuMemHostRegister_v2(p, bytes, flags), "cuMemHostRegister")?;
            let mut d = 0;
            ck(cuMemHostGetDevicePointer_v2(&mut d, p, 0), "cuMemHostGetDevicePointer")?;
            Ok(HostReg { host: p, dptr: d, bytes })
        }
    }
}
impl Drop for HostReg { fn drop(&mut self) { unsafe { cuMemHostUnregister(self.host); } } }

pub struct Module { pub m: CUmodule }
impl Module {
    pub fn load(image: &[u8]) -> Result<Module> {
        let mut m = std::ptr::null_mut();
        unsafe { ck(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), "cuModuleLoadData")? };
        Ok(Module { m })
    }
    /// write a 4-byte __device__ variable of this module (synchronous)
    pub fn set_global_i32(&self, name: &str, v: i32) -> Result<()> {
        let c = CString::new(name).unwrap();
        let (mut d, mut n) = (0 as CUdeviceptr, 0usize);
        unsafe {
            ck(cuModuleGetGlobal_v2(&mut d, &mut n, self.m, c.as_ptr()), &format!("cuModuleGetGlobal({name})"))?;
            ck(cuMemcpyHtoD_v2(d, &v as *const i32 as *const c_void, 4), "cuMemcpyHtoD")
        }
    }
    /// write a __device__ variable of this module from raw bytes (synchronous)
    pub fn set_global_bytes(&self, name: &str, v: &[u8]) -> Result<()> {
        let c = CString::new(name).unwrap();
        let (mut d, mut n) = (0 as CUdeviceptr, 0usize);
        unsafe {
            ck(cuModuleGetGlobal_v2(&mut d, &mut n, self.m, c.as_ptr()), &format!("cuModuleGetGlobal({name})"))?;
            ck(cuMemcpyHtoD_v2(d, v.as_ptr() as *const c_void, v.len().min(n)), "cuMemcpyHtoD")
        }
    }
    pub fn func(&self, name: &str) -> Result<Func> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        unsafe { ck(cuModuleGetFunction(&mut f, self.m, c.as_ptr()), &format!("cuModuleGetFunction({name})"))? };
        Ok(Func { f })
    }
}

#[derive(Clone, Copy)]
pub struct Func { pub f: CUfunction }
impl Func {
    pub fn set_max_dyn_smem(&self, bytes: i32) -> Result<()> {
        unsafe { ck(cuFuncSetAttribute(self.f, FUNC_ATTR_MAX_DYN_SMEM, bytes), "cuFuncSetAttribute") }
    }
    /// Launch with raw argument pointers (each element points at one kernel argument value).
    pub unsafe fn launch(&self, grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32, s: CUstream,
                         args: &mut [*mut c_void]) -> Result<()> {
        if pdl() {
            // programmatic dependent launch: the kernel may start before its predecessor ends (kernels call griddepcontrol.wait)
            let mut a = LaunchAttr { id: 6, pad: 0, val: [0u8; 64] };
            a.val[0] = 1;
            let cfg = LaunchConfig { gx: grid.0, gy: grid.1, gz: grid.2, bx: block.0, by: block.1, bz: block.2, smem, s, attrs: &mut a, nattr: 1 };
            return ck(cuLaunchKernelEx(&cfg, self.f, args.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernelEx");
        }
        ck(cuLaunchKernel(self.f, grid.0, grid.1, grid.2, block.0, block.1, block.2, smem, s,
                          args.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }
}

/// Build the argument-pointer array for a launch: `args![a, b, c]` where each is a local variable.
#[macro_export]
macro_rules! args {
    ($($x:expr),* $(,)?) => { [$( &$x as *const _ as *mut std::ffi::c_void ),*] };
}

pub struct Stream { pub s: CUstream }
/// device-to-device copy on a stream
pub fn copy_d2d(dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: &Stream) -> Result<()> {
    unsafe { ck(cuMemcpyDtoDAsync_v2(dst, src, n, s.s), "cuMemcpyDtoDAsync") }
}
pub fn current_ctx() -> Result<CUcontext> {
    let mut ctx = std::ptr::null_mut();
    unsafe { ck(cuCtxGetCurrent(&mut ctx), "cuCtxGetCurrent")? };
    Ok(ctx)
}
pub fn set_current_ctx(ctx: CUcontext) -> Result<()> {
    unsafe { ck(cuCtxSetCurrent(ctx), "cuCtxSetCurrent") }
}
pub unsafe fn htod_async(dst: CUdeviceptr, src: *const u8, n: usize, s: &Stream) -> Result<()> {
    ck(cuMemcpyHtoDAsync_v2(dst, src as *const c_void, n, s.s), "cuMemcpyHtoDAsync")
}
pub unsafe fn dtoh_async(dst: *mut u8, src: CUdeviceptr, n: usize, s: &Stream) -> Result<()> {
    ck(cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, n, s.s), "cuMemcpyDtoHAsync")
}
pub fn zero_async(dst: u64, n: usize, s: &Stream) -> Result<()> {
    unsafe { ck(cuMemsetD8Async(dst, 0, n, s.s), "cuMemsetD8Async") }
}
impl Stream {
    pub fn null() -> Stream { Stream { s: std::ptr::null_mut() } }
    pub fn new() -> Result<Stream> { let mut s = std::ptr::null_mut(); unsafe { ck(cuStreamCreate(&mut s, 1), "cuStreamCreate")? }; Ok(Stream { s }) }
    /// non-blocking stream with a scheduling priority (lower = more urgent)
    pub fn with_priority(p: i32) -> Result<Stream> { let mut s = std::ptr::null_mut(); unsafe { ck(cuStreamCreateWithPriority(&mut s, 1, p), "cuStreamCreateWithPriority")? }; Ok(Stream { s }) }
    pub fn sync(&self) -> Result<()> { unsafe { ck(cuStreamSynchronize(self.s), "cuStreamSynchronize") } }
    /// Pin a device memory range in GB10's persisting L2 cache (CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1).
    pub fn set_l2_window(&self, base_ptr: u64, num_bytes: usize, hit_ratio: f32) -> Result<()> {
        #[repr(C)]
        struct AccessPolicyWindow { base_ptr: *mut c_void, num_bytes: usize, hit_ratio: f32, hit_prop: i32, miss_prop: i32, _pad: [u64; 4] }
        let val = AccessPolicyWindow { base_ptr: base_ptr as *mut c_void, num_bytes, hit_ratio, hit_prop: 2 /* PERSISTING */, miss_prop: 1 /* STREAMING */, _pad: [0; 4] };
        unsafe { ck(cuStreamSetAttribute(self.s, 1, &val as *const _ as *const c_void), "cuStreamSetAttribute") }
    }
}
pub fn set_persisting_l2_size(bytes: usize) -> Result<()> {
    unsafe { ck(cuCtxSetLimit(0x06 /* CU_LIMIT_PERSISTING_L2_CACHE_SIZE */, bytes), "cuCtxSetLimit") }
}

pub struct Event { pub e: CUevent }
impl Event {
    pub fn new() -> Result<Event> { let mut e = std::ptr::null_mut(); unsafe { ck(cuEventCreate(&mut e, 0), "cuEventCreate")? }; Ok(Event { e }) }
    pub fn record(&self, s: &Stream) -> Result<()> { unsafe { ck(cuEventRecord(self.e, s.s), "cuEventRecord") } }
    /// event without timing (cheap cross-stream ordering)
    pub fn new_sync() -> Result<Event> { let mut e = std::ptr::null_mut(); unsafe { ck(cuEventCreate(&mut e, 2), "cuEventCreate")? }; Ok(Event { e }) }
    /// make stream `s` wait for this event
    pub fn wait_on(&self, s: &Stream) -> Result<()> { unsafe { ck(cuStreamWaitEvent(s.s, self.e, 0), "cuStreamWaitEvent") } }
    pub fn sync(&self) -> Result<()> { unsafe { ck(cuEventSynchronize(self.e), "cuEventSynchronize") } }
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        let mut ms = 0.0; unsafe { ck(cuEventElapsedTime(&mut ms, start.e, self.e), "cuEventElapsedTime")? }; Ok(ms)
    }
}

/// The kernels compiled by build.rs.
mod gen { include!(concat!(env!("OUT_DIR"), "/cubins.rs")); }
pub fn cubin(name: &str) -> &'static [u8] {
    gen::CUBINS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b).unwrap_or_else(|| panic!("no cubin {name}"))
}
pub fn cubin_names() -> Vec<&'static str> { gen::CUBINS.iter().map(|(n, _)| *n).collect() }

/// A captured + instantiated CUDA graph (stream capture, relaxed mode).
pub struct Graph { pub e: CUgraphExec }
unsafe impl Send for Graph {}
impl Stream {
    pub fn begin_capture(&self) -> Result<()> { unsafe { ck(cuStreamBeginCapture_v2(self.s, 2), "cuStreamBeginCapture") } }
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g = std::ptr::null_mut(); let mut e = std::ptr::null_mut();
        unsafe {
            ck(cuStreamEndCapture(self.s, &mut g), "cuStreamEndCapture")?;
            let r = ck(cuGraphInstantiateWithFlags(&mut e, g, 0), "cuGraphInstantiate");
            cuGraphDestroy(g);
            r?;
        }
        Ok(Graph { e })
    }
    pub fn launch_graph(&self, g: &Graph) -> Result<()> { unsafe { ck(cuGraphLaunch(g.e, self.s), "cuGraphLaunch") } }
}

#[repr(C)] struct LaunchAttr { id: u32, pad: u32, val: [u8; 64] }
#[repr(C)] struct LaunchConfig { gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, s: CUstream, attrs: *mut LaunchAttr, nattr: u32 }
/// FERRITE_PDL=1 (default on sm_121a): launch every kernel with programmatic stream serialization
static PDL_PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_pdl_paused(v: bool) { PDL_PAUSED.store(v, std::sync::atomic::Ordering::Relaxed); }
pub fn pdl() -> bool {
    if PDL_PAUSED.load(std::sync::atomic::Ordering::Relaxed) { return false; }
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("FERRITE_PDL").map(|v| v != "0").unwrap_or(true))
}
