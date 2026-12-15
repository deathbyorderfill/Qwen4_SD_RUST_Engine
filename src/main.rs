//! ferrite-qwen4: Rust-native CUDA inference engine for Qwen4-35B-A3B-NVFP4 on GB10 (DGX Spark). std only.
mod chat;
mod cuda;
mod dflash;
mod engine;
mod fp;
mod json;
mod model;
mod safetensors;
mod server;
mod tc;
mod tok;
mod tools;
mod weights;

use std::path::PathBuf;

pub fn default_view() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    format!("{home}/models/Qwen4-35B-A3B-NVFP4")
}

fn usage() -> ! {
    eprintln!("usage: ferrite-qwen4 <info | list [view] [--all] | q4-chat-check <oracle.json> | q4-oracle <oracle.json> | bench-pass | test-tc | test-qsa | test-tk | head-err [oracle.json] | serve [addr] [model] | tokenize ... | chat-render ... | load-test ... | bw | mma-peak | launch-lat | gemm-roof | gemm-bench>");
    std::process::exit(2)
}

pub fn mem_available_gib() -> f64 {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for l in s.lines() {
        if let Some(r) = l.strip_prefix("MemAvailable:") {
            let kb: f64 = r.trim().trim_end_matches("kB").trim().parse().unwrap_or(0.0);
            return kb / 1048576.0;
        }
    }
    0.0
}

fn info() -> Result<(), Box<dyn std::error::Error>> {
    use cuda::attr::*;
    let d = cuda::Device::open(0)?;
    println!("driver {}  device {}  sm_{}{}  SMs {}  clock {} MHz  L2 {} MiB  persisting L2 max {} MiB",
             cuda::Device::driver_version(), d.name(), d.attr(CC_MAJOR), d.attr(CC_MINOR), d.attr(SM_COUNT),
             d.attr(CLOCK_RATE) / 1000, d.attr(L2_CACHE_SIZE) >> 20, d.attr(MAX_PERSISTING_L2) >> 20);
    println!("integrated {}  pageable access {}  (host page tables {})  concurrent managed {}  host-register {}  host-ptr-for-registered {}",
             d.attr(INTEGRATED), d.attr(PAGEABLE_MEMORY_ACCESS), d.attr(PAGEABLE_USES_HOST_PAGE_TABLES), d.attr(CONCURRENT_MANAGED_ACCESS),
             d.attr(HOST_REGISTER_SUPPORTED), d.attr(HOST_PTR_FOR_REGISTERED_MEM));
    println!("smem/SM {} KiB  smem/block optin {} KiB  threads/SM {}", d.attr(MAX_SMEM_PER_SM) >> 10, d.attr(MAX_SMEM_PER_BLOCK_OPTIN) >> 10, d.attr(MAX_THREADS_PER_SM));
    let (f, t) = d.mem_info();
    println!("mem free {:.1} GiB / total {:.1} GiB   host MemAvailable {:.1} GiB", f as f64 / 1073741824.0, t as f64 / 1073741824.0, mem_available_gib());
    println!("cubins: {:?}", cuda::cubin_names());
    Ok(())
}

fn list(view: &str, all: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let v = safetensors::View::open(&PathBuf::from(view))?;
    let total: usize = v.tensors.iter().map(|t| t.nbytes).sum();
    println!("view {}: {} files, {} tensors, {:.2} GiB, header scan {:.0} ms", view, v.files.len(), v.tensors.len(),
             total as f64 / 1073741824.0, t0.elapsed().as_secs_f64() * 1e3);
    let mut groups: std::collections::BTreeMap<(String, String), (usize, usize, Vec<usize>)> = Default::default();
    for t in &v.tensors {
        let mut pat = String::new();
        let mut in_num = false;
        for c in t.name.chars() {
            if c.is_ascii_digit() { if !in_num { pat.push('#'); in_num = true; } } else { in_num = false; pat.push(c); }
        }
        let e = groups.entry((pat, format!("{:?}", t.dtype))).or_insert((0, 0, t.shape.clone()));
        e.0 += 1; e.1 += t.nbytes;
    }
    if all {
        for t in &v.tensors { println!("{}\t{:?}\t{:?}\t{}", t.name, t.dtype, t.shape, t.nbytes); }
    }
    println!("{:>6} {:>10}  {:<8} {:<18} pattern", "count", "MiB", "dtype", "shape(first)");
    for ((pat, dt), (n, b, shape)) in &groups {
        println!("{:>6} {:>10.1}  {:<8} {:<18} {}", n, *b as f64 / 1048576.0, dt, format!("{:?}", shape), pat);
    }
    Ok(())
}

fn tokenize(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let t = tok::Tokenizer::load(std::path::Path::new(&a[0]))?;
    eprintln!("tokenizer loaded in {:.0} ms ({} vocab)", t0.elapsed().as_secs_f64() * 1e3, t.vocab.len());
    if a.get(1).map(|s| s.as_str()) == Some("--bench") {
        let s = std::fs::read_to_string(&a[2])?;
        let t1 = std::time::Instant::now();
        let ids = t.encode(&s);
        let dt = t1.elapsed().as_secs_f64();
        let ok = t.decode(&ids) == s;
        println!("{} bytes -> {} tokens in {:.1} ms ({:.1} MB/s), roundtrip {}", s.len(), ids.len(), dt * 1e3, s.len() as f64 / dt / 1e6, ok);
        return Ok(());
    }
    for f in &a[1..] {
        let s = std::fs::read_to_string(f)?;
        let ids = t.encode(&s);
        println!("{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}

fn chat_render(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let j = json::Json::parse(&std::fs::read_to_string(&a[0])?)?;
    let mut out = vec![];
    for c in j.as_arr().ok_or("cases must be an array")? {
        let o = chat::ChatOpts {
            enable_thinking: c.get("enable_thinking").and_then(|x| x.as_bool()),
            reasoning_effort: c.get("reasoning_effort").and_then(|x| x.as_str()).map(|s| s.to_string()),
            preserve_thinking: c.get("preserve_thinking").and_then(|x| x.as_bool()),
            add_generation_prompt: true,
        };
        let r = chat::normalize(c.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]))
            .and_then(|m| chat::render(&m, c.get("tools").and_then(|x| x.as_arr()), &o));
        out.push(match r { Ok(s) => json::Json::Str(s), Err(e) => json::Json::Obj(vec![("error".into(), json::Json::Str(e))]) });
    }
    println!("{}", json::Json::Arr(out).dump());
    Ok(())
}

fn load_test(view: &str, prefix: &str, drop: bool) -> Result<(), Box<dyn std::error::Error>> {
    if mem_available_gib() < 8.0 { return Err("MemAvailable < 8 GiB".into()); }
    let d = cuda::Device::open(0)?;
    let v = safetensors::View::open(&PathBuf::from(view))?;
    let total: usize = v.tensors.iter().filter(|t| t.name.starts_with(prefix)).map(|t| t.nbytes).sum();
    if total as f64 / 1073741824.0 > (mem_available_gib() - 8.0).min(20.0) {
        return Err(format!("{:.1} GiB too large while sharing the GPU", total as f64 / 1073741824.0).into());
    }
    let w = weights::Weights::load(&v, &|n: &str| n.starts_with(prefix), drop, true)?;
    d.sync()?;
    let mut checked = 0; let mut names: Vec<&String> = w.map.keys().collect(); names.sort();
    for n in names.iter().step_by(97) {
        let t = &w.map[*n]; let nb = t.info.nbytes.min(4 << 20);
        let host = &v.bytes(n).unwrap()[..nb];
        let mut back = vec![0u8; nb];
        unsafe { cuda::dtoh_raw(back.as_mut_ptr(), t.ptr, nb)?; }
        if back != host { return Err(format!("{n}: device copy differs").into()); }
        checked += 1;
    }
    println!("load-test OK: {} tensors, {:.2} GiB, {} verified byte-exact", w.map.len(), w.bytes as f64 / 1073741824.0, checked);
    Ok(())
}

fn serve_echo(addr: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = std::env::var("FERRITE_MODEL").unwrap_or_else(|_| default_view());
    let tok = std::sync::Arc::new(tok::Tokenizer::load_from_dir(&tok_dir)?);
    let im_start = tok.id("<|im_start|>").unwrap();
    let eos = vec![tok.id("<|im_end|>").unwrap(), tok.id("<|endoftext|>").unwrap()];
    let think_end = tok.id("</think>");
    let srv = std::sync::Arc::new(server::Server { tok, engine: std::sync::Arc::new(server::EchoEngine { im_start }), model: "qwen4".into(), eos, think_end });
    srv.serve(addr)?;
    Ok(())
}

fn serve(addr: &str, name: &str, view: &str) -> Result<(), Box<dyn std::error::Error>> {
    let t_boot = std::time::Instant::now();
    let tok = std::sync::Arc::new(tok::Tokenizer::load_from_dir(view)?);
    let eos = vec![tok.id("<|im_end|>").unwrap(), tok.id("<|endoftext|>").unwrap()];
    let think_end = tok.id("</think>");
    eprintln!("ferrite: </think> token {:?}", think_end);
    let engine = engine::BatchEngine::start(view)?;
    eprintln!("ferrite: server boot total {:.2} s (listening on {addr}, model={name})", t_boot.elapsed().as_secs_f64());
    let srv = std::sync::Arc::new(server::Server { tok, engine: std::sync::Arc::new(engine), model: name.into(), eos, think_end });
    srv.serve(addr)?;
    Ok(())
}

fn bw() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("read_bw")?;
    let n = std::env::var("FERRITE_BW_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(1usize << 30);
    let b = cuda::DBuf::new(n)?; b.zero()?; let o = cuda::DBuf::new(4)?;
    let s = cuda::Stream::new()?;
    for blocks in [48u32, 96, 192, 384, 768, 1536] {
        for threads in [256u32, 512] {
            let (p, n16, op) = (b.ptr, (n / 16) as u64, o.ptr);
            let mut a = args![p, n16, op];
            unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
            let (e0, e1) = (cuda::Event::new()?, cuda::Event::new()?);
            e0.record(&s)?;
            for _ in 0..5 { unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; } }
            e1.record(&s)?; e1.sync()?;
            let ms = e1.elapsed_ms(&e0)? as f64 / 5.0;
            println!("blocks {blocks:5} x {threads}: {:6.1} GB/s", n as f64 / ms / 1e6);
        }
    }
    d.sync()?; Ok(())
}

/// launch-lat: per-kernel latency of an empty kernel inside a CUDA graph (the floor every extra launch in a pass pays).
fn launch_lat() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("read_bw")?;
    let b = cuda::DBuf::new(1 << 20)?; b.zero()?; let o = cuda::DBuf::new(4)?;
    let s = cuda::Stream::new()?;
    for (blocks, threads) in [(1u32, 32u32), (1, 256), (8, 256), (48, 128), (200, 128), (512, 128)] {
        let (p, n16, op) = (b.ptr, 0u64, o.ptr);
        let n = 1000;
        s.begin_capture()?;
        for _ in 0..n { unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut args![p, n16, op])?; } }
        let g = s.end_capture()?;
        s.launch_graph(&g)?; s.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..5 { s.launch_graph(&g)?; s.sync()?; }
        println!("empty kernel {blocks:4} x {threads:3}: {:5.2} us/launch (graph of {n}, pdl={})", t.elapsed().as_secs_f64() * 1e6 / (5 * n) as f64, cuda::pdl());
    }
    d.sync()?; Ok(())
}

fn mma_peak() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("mma_peak")?;
    let o = cuda::DBuf::new(4)?; let s = cuda::Stream::new()?;
    for kind in [0i32, 2, 1, 3, 4, 6] { for (blocks, threads) in [(48u32, 128u32), (48, 256), (96, 256), (192, 256), (384, 512)] {
        let (it, op) = (4096i32, o.ptr);
        let mut a = args![it, kind, op];
        unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
        let (e0, e1) = (cuda::Event::new()?, cuda::Event::new()?);
        e0.record(&s)?;
        unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
        e1.record(&s)?; e1.sync()?;
        let ms = e1.elapsed_ms(&e0)? as f64;
        let k = if kind == 1 { 32.0 } else { 16.0 };
        let fl = 2.0 * 16.0 * 8.0 * k * 8.0 * it as f64 * (blocks * threads / 32) as f64;
        println!("mma kind {kind} ({}) {blocks}x{threads}: {:6.1} TFLOPS", ["bf16", "e4m3", "f16", "bf16x1", "bf16x2", "", "bf16x4"][kind as usize], fl / ms * 1e-9);
    } }
    d.sync()?; Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 { usage(); }
    let view = std::env::var("FERRITE_MODEL").unwrap_or_else(|_| default_view());
    let arg_view = a.get(2).filter(|s| !s.starts_with("--")).cloned().unwrap_or_else(|| view.clone());
    let flag = |f: &str| a.iter().any(|x| x == f);
    let r = match a[1].as_str() {
        "info" => info(),
        "list" => list(&arg_view, flag("--all")),
        "bw" => bw(),
        "mma-peak" => mma_peak(),
        "launch-lat" => launch_lat(),
        "gemm-roof" => tc::gemm_roof(),
        "gemm-bench" => tc::gemm_bench(),
        "hc-bench" => tc::hc_bench(),
        "serve" => serve(
            a.get(2).map(|s| s.as_str()).unwrap_or("0.0.0.0:30000"),
            a.get(3).map(|s| s.as_str()).unwrap_or("qwen4"),
            a.get(4).map(|s| s.as_str()).unwrap_or(&view),
        ),
        "q4-chat-check" => model::q4_chat_check(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "q4-oracle" => model::q4_oracle(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-dflash" => model::test_dflash(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-tree" => model::test_tree(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-rowbisect" => model::test_rowbisect(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-rowseq" => model::test_rowseq(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-gdnrace" => model::test_gdnrace(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-prefilldet" => model::test_prefilldet(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "test-rowdep" => model::test_rowdep(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "bench-pass" => model::bench_pass(&view),
        "score-check" => model::score_check(&view, a.get(2).map(|s| s.as_str())),
        "prefill-hash" => model::prefill_hash(&view),
        "dump-moe-cal" => model::dump_moe_cal(&view, a.get(2).map(|s| s.as_str()).unwrap_or(""), a.get(3).map(|s| s.as_str()).unwrap_or("")),
        "test-tools" => tools::selftest(),
        "test-tc" => tc::test(&arg_view),
        "test-qsa" => model::test_qsa(),
        "test-tk" => model::test_tk(),
        "head-err" => model::head_err(&view, a.get(2).map(|s| s.as_str()).unwrap_or("bench/sglang_oracle.json")),
        "tokenize" => tokenize(&a[2..]),
        "chat-render" => chat_render(&a[2..]),
        "serve-echo" => serve_echo(a.get(2).map(|s| s.as_str()).unwrap_or("127.0.0.1:8091")),
        "load-test" => load_test(&arg_view, a.get(3).map(|s| s.as_str()).unwrap_or("model.language_model.layers.0."), flag("--drop-cache")),
        _ => usage(),
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}
