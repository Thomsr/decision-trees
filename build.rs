fn main() {
    // Instruct cargo to tell rustc to link the fq_solver library, CUDA runtime, and C++ stdlib
    println!("cargo:rustc-link-search=native=src/kernels");
    println!("cargo:rustc-link-lib=static=fq_solver");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
