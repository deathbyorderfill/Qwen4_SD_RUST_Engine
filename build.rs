// Compiles kernels/*.cu in parallel to cubins for GB10 (sm_121a) with nvcc; the binary embeds them (include_bytes!).
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let arch = env::var("FERRITE_ARCH").unwrap_or_else(|_| "sm_121a".into());
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=FERRITE_ARCH");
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
