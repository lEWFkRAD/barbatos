use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let cuda_dir = workspace_root.join("cuda");
    let include_dir = cuda_dir.join("include");
    let src_dir = cuda_dir.join("src");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", include_dir.join("kiln_cuda.h").display());
    println!("cargo:rerun-if-changed={}", include_dir.join("kiln_pdl.cuh").display());

    let mut cu_files: Vec<PathBuf> = std::fs::read_dir(&src_dir)
        .expect("read cuda/src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cu"))
        .collect();
    cu_files.sort();

    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });
    let cuda_arch = env::var("KILN_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());

    let mut objs = Vec::new();
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&nvcc)
            .args([
                "-c",
                "-std=c++20",
                "-O3",
                "--use_fast_math",
                &format!("-arch={cuda_arch}"),
                "-Xcompiler",
                "-fPIC",
                "-I",
                include_dir.to_str().unwrap(),
                cu.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {}", cu.display());
        objs.push(obj);
    }

    let lib_path = out_dir.join("libkiln_cuda.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libkiln_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kiln_cuda");

    for lib_dir in ["/usr/local/cuda/lib64", "/usr/local/cuda-13.0/lib64", "/usr/lib/x86_64-linux-gnu"] {
        if PathBuf::from(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
