//! safetensors reader over a TensorFold "view" directory (symlinks to container paths). mmap, zero-copy. std only.
#![allow(dead_code)]
use crate::json::Json;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
pub const MADV_SEQUENTIAL: i32 = 2;
pub const MADV_WILLNEED: i32 = 3;
pub const MADV_DONTNEED: i32 = 4;

pub struct Mmap { pub ptr: *const u8, pub len: usize }
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}
impl Mmap {
    pub fn open(p: &Path) -> std::io::Result<Mmap> {
        let f = File::open(p)?;
        let len = f.metadata()?.len() as usize;
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
        if ptr as isize == -1 { return Err(std::io::Error::last_os_error()); }
        Ok(Mmap { ptr: ptr as *const u8, len })
    }
    pub fn bytes(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    pub fn advise(&self, off: usize, len: usize, adv: i32) {
        let pg = 4096usize; let a = off & !(pg - 1);
        unsafe { madvise(self.ptr.add(a) as *mut c_void, len + (off - a), adv); }
    }
}
impl Drop for Mmap { fn drop(&mut self) { unsafe { munmap(self.ptr as *mut c_void, self.len); } } }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType { F32, F16, BF16, F8E4M3, F8E5M2, U8, I8, I16, I32, I64, U32, Bool, Other }
impl DType {
    pub fn parse(s: &str) -> DType {
        match s {
            "F32" => DType::F32, "F16" => DType::F16, "BF16" => DType::BF16, "F8_E4M3" => DType::F8E4M3,
            "F8_E5M2" => DType::F8E5M2, "U8" => DType::U8, "I8" => DType::I8, "I16" => DType::I16, "I32" => DType::I32,
            "I64" => DType::I64, "U32" => DType::U32, "BOOL" => DType::Bool, _ => DType::Other,
        }
    }
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4, DType::F16 | DType::BF16 | DType::I16 => 2, DType::I64 => 8, _ => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo { pub name: String, pub dtype: DType, pub shape: Vec<usize>, pub file: usize, pub offset: usize, pub nbytes: usize }

pub struct View { pub dir: PathBuf, pub files: Vec<PathBuf>, pub maps: Vec<Mmap>, pub tensors: Vec<TensorInfo>, pub by_name: HashMap<String, usize> }

/// Resolve a view entry: symlink targets are container paths (/nvfp2/..., /models/...) that may not exist on the host.
pub fn resolve(p: &Path) -> PathBuf {
    let t = match std::fs::read_link(p) { Ok(t) => if t.is_absolute() { t } else { p.parent().unwrap().join(t) }, Err(_) => return p.to_path_buf() };
    if t.exists() { return t; }
    let s = t.to_string_lossy().to_string();
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let nv = std::env::var("FERRITE_NVFP2").unwrap_or_else(|_| format!("{home}/nvfp2"));
    let md = std::env::var("FERRITE_MODELS").unwrap_or_else(|_| format!("{home}/models"));
    if let Some(r) = s.strip_prefix("/nvfp2/") { return PathBuf::from(format!("{nv}/{r}")); }
    if let Some(r) = s.strip_prefix("/models/") { return PathBuf::from(format!("{md}/{r}")); }
    t
}

pub fn parse_header(buf: &[u8]) -> Result<(Vec<(String, DType, Vec<usize>, usize, usize)>, usize), String> {
    if buf.len() < 8 { return Err("short file".into()); }
    let n = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
    if 8 + n > buf.len() { return Err("header past end".into()); }
    let h = std::str::from_utf8(&buf[8..8 + n]).map_err(|e| e.to_string())?;
    let j = Json::parse(h.trim_end_matches(' '))?;
    let base = 8 + n;
    let mut out = vec![];
    for (k, v) in j.as_obj().ok_or("header not an object")? {
        if k == "__metadata__" { continue; }
        let dt = DType::parse(v.get("dtype").and_then(|x| x.as_str()).ok_or("dtype")?);
        let shape: Vec<usize> = v.get("shape").and_then(|x| x.as_arr()).ok_or("shape")?.iter().map(|x| x.as_i64().unwrap() as usize).collect();
        let off = v.get("data_offsets").and_then(|x| x.as_arr()).ok_or("offsets")?;
        let (a, b) = (off[0].as_i64().unwrap() as usize, off[1].as_i64().unwrap() as usize);
        if base + b > buf.len() { return Err(format!("{k}: data past end")); }
        out.push((k.clone(), dt, shape, base + a, b - a));
    }
    Ok((out, base))
}

impl View {
    pub fn open(dir: &Path) -> Result<View, String> {
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
        names.sort();
        let mut v = View { dir: dir.to_path_buf(), files: vec![], maps: vec![], tensors: vec![], by_name: HashMap::new() };
        for p in names {
            let r = resolve(&p);
            let m = Mmap::open(&r).map_err(|e| format!("{}: {e}", r.display()))?;
            let (ts, _) = parse_header(m.bytes()).map_err(|e| format!("{}: {e}", r.display()))?;
            let fi = v.files.len();
            for (name, dtype, shape, offset, nbytes) in ts {
                let expect: usize = shape.iter().product::<usize>() * dtype.size();
                if dtype != DType::Other && expect != nbytes { return Err(format!("{name}: {nbytes} bytes vs shape {shape:?}")); }
                let ti = TensorInfo { name: name.clone(), dtype, shape, file: fi, offset, nbytes };
                if let Some(&prev) = v.by_name.get(&name) {
                    // Later sorted shard (e.g. z_lora_merged.safetensors) overrides base weights in-place.
                    v.tensors[prev] = ti;
                } else {
                    v.by_name.insert(name, v.tensors.len());
                    v.tensors.push(ti);
                }
            }
            v.files.push(r);
            v.maps.push(m);
        }
        Ok(v)
    }
    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.by_name.get(name).map(|&i| &self.tensors[i]) }
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.info(name)?;
        Some(&self.maps[t.file].bytes()[t.offset..t.offset + t.nbytes])
    }
    pub fn f32_scalar(&self, name: &str) -> Option<f32> {
        let b = self.bytes(name)?; Some(f32::from_le_bytes(b[0..4].try_into().ok()?))
    }
}
