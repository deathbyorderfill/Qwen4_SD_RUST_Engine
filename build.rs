// Compiles kernels/*.cu in parallel to cubins for Blackwell (auto-detects sm_120a on RTX 5090 / sm_121a on DGX Spark GB10).
use std::{env, fs, path::{Path, PathBuf}, process::Command};

fn detect_arch() -> String {
    if let Ok(a) = env::var("FERRITE_ARCH") {
        if !a.is_empty() { return a; }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let cap = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = cap.lines().next() {
                let c = first.trim();
                if let Some((maj, min)) = c.split_once('.') {
                    if let (Ok(m), Ok(n)) = (maj.parse::<u32>(), min.parse::<u32>()) {
                        return format!("sm_{m}{n}a");
                    }
                }
            }
        }
    }
    "sm_121a".into()
}

fn detect_nvcc() -> String {
    if let Ok(n) = env::var("NVCC") {
        if !n.is_empty() { return n; }
    }
    if Path::new("/usr/local/cuda/bin/nvcc").exists() {
        "/usr/local/cuda/bin/nvcc".into()
    } else {
        "nvcc".into()
    }
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = detect_nvcc();
    let arch = detect_arch();
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=FERRITE_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    let mut files = vec![];
    for e in fs::read_dir("kernels").unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "cu").unwrap_or(false) {
            println!("cargo:rerun-if-changed={}", p.display());
            files.push(p);
        }
    }
    files.sort();
    let mut names = vec![];
    std::thread::scope(|s| {
        let mut hs = vec![];
        for p in &files {
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let cubin = out.join(format!("{stem}.cubin"));
            let nvcc_ = nvcc.clone();
            let arch_ = arch.clone();
            names.push(stem);
            hs.push(s.spawn(move || {
                let st = Command::new(&nvcc_)
                    .args(["-cubin", "-O3", "-std=c++17", "-lineinfo"])
                    .arg(format!("-arch={arch_}"))
                    .arg("-Ikernels")
                    .arg("-o").arg(&cubin).arg(p)
                    .status().expect("nvcc not runnable");
                assert!(st.success(), "nvcc failed on {}", p.display());
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    names.sort();
    let mut src = String::from("pub static CUBINS: &[(&str, &[u8])] = &[\n");
    for n in &names {
        src += &format!("    (\"{n}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.cubin\"))),\n");
    }
    src += "];\n";
    fs::write(out.join("cubins.rs"), src).unwrap();
}
