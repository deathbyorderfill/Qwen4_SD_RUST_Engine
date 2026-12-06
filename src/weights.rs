//! Fast parallel device weight store: chunked 32 MiB sequential pread + double-buffered pinned async H2D
//! across files, then drops file pages from Linux page cache (`POSIX_FADV_DONTNEED`) so unified memory never doubles.
#![allow(dead_code)]
use crate::cuda::{self, DBuf, Pinned, Stream};
use crate::safetensors::{TensorInfo, View};
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};

extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
const POSIX_FADV_SEQUENTIAL: i32 = 2;
const POSIX_FADV_DONTNEED: i32 = 4;

pub struct DTensor { pub ptr: u64, pub info: TensorInfo }
pub struct Weights { pub arenas: Vec<DBuf>, pub temp_arenas: Vec<DBuf>, pub map: HashMap<String, DTensor>, pub bytes: usize, pub temp_bytes: usize }

const ARENA: usize = 1 << 30;   // 1 GiB arenas
const ALIGN: usize = 256;

impl Weights {
    pub fn load(v: &View, want: &dyn Fn(&str) -> bool, drop_cache: bool, verbose: bool) -> Result<Weights, Box<dyn std::error::Error>> {
        Self::load_split(v, want, &|_| false, drop_cache, verbose)
    }
    pub fn load_split(v: &View, want: &dyn Fn(&str) -> bool, is_temp: &dyn Fn(&str) -> bool, drop_cache: bool, verbose: bool) -> Result<Weights, Box<dyn std::error::Error>> {
        let t0 = std::time::Instant::now();
        let mut sel: Vec<&TensorInfo> = v.tensors.iter().filter(|t| want(&t.name)).collect();
        sel.sort_by_key(|t| (t.file, t.offset));

        let mut arena_sizes: Vec<usize> = vec![];
        let mut temp_sizes: Vec<usize> = vec![];
        let mut by_file: HashMap<usize, Vec<(bool, usize, usize, &TensorInfo)>> = HashMap::new();
        let (mut used, mut tused) = (ARENA, ARENA);
        let (mut total_bytes, mut temp_bytes) = (0usize, 0usize);
        for t in sel {
            let need = (t.nbytes + ALIGN - 1) / ALIGN * ALIGN;
            let tmp = is_temp(&t.name);
            if tmp {
                if temp_sizes.is_empty() || tused + need > ARENA.max(need) {
                    temp_sizes.push(ARENA.max(need));
                    tused = 0;
                }
                let ai = temp_sizes.len() - 1;
                by_file.entry(t.file).or_default().push((true, ai, tused, t));
                tused += need;
                temp_bytes += t.nbytes;
            } else {
                if arena_sizes.is_empty() || used + need > ARENA.max(need) {
                    arena_sizes.push(ARENA.max(need));
                    used = 0;
                }
                let ai = arena_sizes.len() - 1;
                by_file.entry(t.file).or_default().push((false, ai, used, t));
                used += need;
            }
            total_bytes += t.nbytes;
        }
        if let Some(last) = arena_sizes.last_mut() {
            if used > 0 && used < *last { *last = used; }
        }
        if let Some(last) = temp_sizes.last_mut() {
            if tused > 0 && tused < *last { *last = tused; }
        }

        let mut arenas = Vec::with_capacity(arena_sizes.len());
        for sz in arena_sizes { arenas.push(DBuf::new(sz)?); }
        let mut temp_arenas = Vec::with_capacity(temp_sizes.len());
        for sz in temp_sizes { temp_arenas.push(DBuf::new(sz)?); }

        let mut map = HashMap::with_capacity(by_file.values().map(|v| v.len()).sum());
        let mut jobs: Vec<(usize, Vec<(u64, usize, usize)>)> = Vec::with_capacity(by_file.len());
        let mut fkeys: Vec<usize> = by_file.keys().copied().collect();
        fkeys.sort();
        for fi in fkeys {
            let list = &by_file[&fi];
            let mut spans = Vec::with_capacity(list.len());
            for &(tmp, ai, off, t) in list {
                let dptr = if tmp { temp_arenas[ai].ptr } else { arenas[ai].ptr } + off as u64;
                map.insert(t.name.clone(), DTensor { ptr: dptr, info: t.clone() });
                spans.push((dptr, t.offset, t.nbytes));
            }
            jobs.push((fi, spans));
        }

        let ctx_ptr = cuda::current_ctx()? as usize;
        let nthreads: usize = std::env::var("FERRITE_LOAD_THREADS").ok().and_then(|x| x.parse().ok()).unwrap_or(8).clamp(1, 12).min(jobs.len().max(1));
        let next_job = AtomicUsize::new(0);
        let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    if let Err(e) = cuda::set_current_ctx(ctx_ptr as cuda::CUcontext) {
                        *err_slot.lock().unwrap() = Some(e.to_string());
                        return;
                    }
                    const STAGE: usize = 32 << 20;
                    const RBUF: usize = 16 << 20;
                    let Ok(s0) = Pinned::new(STAGE) else { *err_slot.lock().unwrap() = Some("Pinned alloc failed".into()); return; };
                    let Ok(s1) = Pinned::new(STAGE) else { *err_slot.lock().unwrap() = Some("Pinned alloc failed".into()); return; };
                    let mut stages = [s0, s1];
                    let mut rbuf = vec![0u8; RBUF];
                    let Ok(st0) = Stream::new() else { *err_slot.lock().unwrap() = Some("Stream create failed".into()); return; };
                    let Ok(st1) = Stream::new() else { *err_slot.lock().unwrap() = Some("Stream create failed".into()); return; };
                    let streams = [st0, st1];
                    let mut cur = 0usize;
                    let mut in_flight = [false, false];

                    loop {
                        let ji = next_job.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs.len() { break; }
                        let (fi, ref spans) = jobs[ji];
                        let Ok(fh) = std::fs::File::open(&v.files[fi]) else {
                            *err_slot.lock().unwrap() = Some(format!("open {:?}", v.files[fi]));
                            return;
                        };
                        let flen = fh.metadata().map(|m| m.len() as usize).unwrap_or(0);
                        unsafe { posix_fadvise(fh.as_raw_fd(), 0, 0, POSIX_FADV_SEQUENTIAL); }
                        let mut rb_off = 0usize;
                        let mut rb_len = 0usize;
                        let mut st_used = 0usize;
                        let mut st_dst = 0u64;
                        let launch_flush = |cur: &mut usize, st_used: &mut usize, st_dst: u64, stages: &mut [Pinned; 2], in_flight: &mut [bool; 2]| -> Result<(), String> {
                            if *st_used > 0 {
                                unsafe { cuda::htod_async(st_dst, stages[*cur].ptr, *st_used, &streams[*cur]).map_err(|e| e.to_string())?; }
                                in_flight[*cur] = true;
                                *st_used = 0;
                                *cur ^= 1;
                                if in_flight[*cur] {
                                    streams[*cur].sync().map_err(|e| e.to_string())?;
                                    in_flight[*cur] = false;
                                }
                            }
                            Ok(())
                        };
                        for &(dptr, soff, nb) in spans {
                            let need = (nb + ALIGN - 1) / ALIGN * ALIGN;
                            if need > STAGE {
                                if let Err(e) = launch_flush(&mut cur, &mut st_used, st_dst, &mut stages, &mut in_flight) { *err_slot.lock().unwrap() = Some(e); return; }
                                let mut done = 0usize;
                                while done < nb {
                                    let ch = (nb - done).min(STAGE);
                                    if let Err(e) = fh.read_exact_at(&mut stages[cur].slice()[..ch], (soff + done) as u64) {
                                        *err_slot.lock().unwrap() = Some(e.to_string());
                                        return;
                                    }
                                    st_used = ch;
                                    st_dst = dptr + done as u64;
                                    if let Err(e) = launch_flush(&mut cur, &mut st_used, st_dst, &mut stages, &mut in_flight) { *err_slot.lock().unwrap() = Some(e); return; }
                                    done += ch;
                                }
                            } else {
                                if st_used + need > STAGE || (st_used > 0 && st_dst + st_used as u64 != dptr) {
                                    if let Err(e) = launch_flush(&mut cur, &mut st_used, st_dst, &mut stages, &mut in_flight) { *err_slot.lock().unwrap() = Some(e); return; }
                                }
                                if st_used == 0 { st_dst = dptr; }
                                if nb <= RBUF {
                                    if soff < rb_off || soff + nb > rb_off + rb_len {
                                        let want_n = RBUF.min(flen.saturating_sub(soff));
                                        if let Err(e) = fh.read_exact_at(&mut rbuf[..want_n], soff as u64) {
                                            *err_slot.lock().unwrap() = Some(e.to_string());
                                            return;
                                        }
                                        rb_off = soff;
                                        rb_len = want_n;
                                    }
                                    let r0 = soff - rb_off;
                                    stages[cur].slice()[st_used..st_used + nb].copy_from_slice(&rbuf[r0..r0 + nb]);
                                } else if let Err(e) = fh.read_exact_at(&mut stages[cur].slice()[st_used..st_used + nb], soff as u64) {
                                    *err_slot.lock().unwrap() = Some(e.to_string());
                                    return;
                                }
                                st_used += need;
                            }
                        }
                        if let Err(e) = launch_flush(&mut cur, &mut st_used, st_dst, &mut stages, &mut in_flight) { *err_slot.lock().unwrap() = Some(e); return; }
                        for i in 0..2 {
                            if in_flight[i] {
                                if let Err(e) = streams[i].sync() { *err_slot.lock().unwrap() = Some(e.to_string()); return; }
                                in_flight[i] = false;
                            }
                        }
                        if drop_cache {
                            unsafe { posix_fadvise(fh.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED); }
                        }
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() { return Err(e.into()); }

        if verbose {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("weights: {} tensors, {:.2} GiB in {}+{} arenas ({} threads), {:.2} s ({:.1} GB/s)",
                      map.len(), total_bytes as f64 / 1073741824.0, arenas.len(), temp_arenas.len(), nthreads, dt, total_bytes as f64 / dt / 1e9);
        }
        Ok(Weights { arenas, temp_arenas, map, bytes: total_bytes, temp_bytes })
    }
    pub fn drop_temp(&mut self) -> usize {
        let freed: usize = self.temp_arenas.iter().map(|a| a.bytes).sum();
        self.temp_arenas.clear();
        self.temp_bytes = 0;
        freed
    }
    pub fn get(&self, name: &str) -> Option<&DTensor> { self.map.get(name) }
    pub fn ptr(&self, name: &str) -> u64 { self.map.get(name).unwrap_or_else(|| panic!("weight {name} not loaded")).ptr }
}
