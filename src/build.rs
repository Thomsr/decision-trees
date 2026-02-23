// build.rs

use std::process::Command;
use std::path::PathBuf;

fn main() {
    // Always rerun
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda/fq_solver.cu");
    println!("cargo:rerun-if-changed=cuda/fq_solver.h");

    let out_dir  = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("fq_solver.o");
    let lib_path = out_dir.join("libfq_solver.a");

    eprintln!("=== build.rs running ===");
    eprintln!("OUT_DIR = {}", out_dir.display());

    // -----------------------------------------------------------------------
    // Find nvcc
    // -----------------------------------------------------------------------
    let nvcc = find_nvcc();
    eprintln!("nvcc = {}", nvcc);

    // -----------------------------------------------------------------------
    // Compile .cu -> .o
    // -----------------------------------------------------------------------
    let cu_src = PathBuf::from("cuda/fq_solver.cu");
    eprintln!("compiling {} -> {}", cu_src.display(), obj_path.display());

    let output = Command::new(&nvcc)
        .args(&[
            "-O3",
            "-arch=sm_86",           // RTX 3060 Ti — change if different GPU
            "--compiler-options", "-fPIC",
            "-c",
            cu_src.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("Failed to spawn nvcc: {}", e));

    eprintln!("nvcc stdout: {}", String::from_utf8_lossy(&output.stdout));
    eprintln!("nvcc stderr: {}", String::from_utf8_lossy(&output.stderr));

    if !output.status.success() {
        panic!("nvcc compilation failed (status: {})", output.status);
    }

    eprintln!("nvcc succeeded, running ar...");

    // -----------------------------------------------------------------------
    // Pack .o -> libfq_solver.a
    // -----------------------------------------------------------------------
    let ar = Command::new("ar")
        .args(&["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .output()
        .expect("ar not found");

    eprintln!("ar stderr: {}", String::from_utf8_lossy(&ar.stderr));

    if !ar.status.success() {
        panic!("ar failed");
    }

    eprintln!("ar succeeded: {}", lib_path.display());

    // -----------------------------------------------------------------------
    // Linker flags
    // -----------------------------------------------------------------------
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fq_solver");

    let cuda_lib = find_cuda_lib();
    eprintln!("CUDA lib dir = {}", cuda_lib);
    println!("cargo:rustc-link-search=native={}", cuda_lib);
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");

    eprintln!("=== build.rs done ===");
}

fn find_nvcc() -> String {
    let candidates = [
        "nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/cuda/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ];
    for c in &candidates {
        if Command::new(c).arg("--version").output().is_ok() {
            return c.to_string();
        }
    }
    panic!(
        "nvcc not found. Install CUDA toolkit and add it to PATH:\n  \
         export PATH=/usr/local/cuda/bin:$PATH"
    );
}

fn find_cuda_lib() -> String {
    if let Ok(p) = std::env::var("CUDA_PATH") {
        let lib = format!("{}/lib64", p);
        if std::path::Path::new(&lib).exists() {
            return lib;
        }
    }
    for c in &[
        "/usr/local/cuda/lib64",
        "/usr/cuda/lib64",
        "/opt/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ] {
        if std::path::Path::new(c).exists() {
            return c.to_string();
        }
    }
    "/usr/local/cuda/lib64".to_string()
}