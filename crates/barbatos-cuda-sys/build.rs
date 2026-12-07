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

    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH_LIST");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", include_dir.display());

    let mut header_files: Vec<PathBuf> = std::fs::read_dir(&include_dir)
        .expect("read cuda/include")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| matches!(p.extension().and_then(|s| s.to_str()), Some("h" | "cuh")))
        .collect();
    header_files.sort();
    for hdr in &header_files {
        println!("cargo:rerun-if-changed={}", hdr.display());
    }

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
    let cuda_arch = env::var("BARBATOS_CUDA_ARCH").unwrap_or_else(|_| "sm_120a".to_string());
    let arch_list: Vec<String> = env::var("BARBATOS_CUDA_ARCH_LIST")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let arch_key = if arch_list.is_empty() {
        cuda_arch.clone()
    } else {
        format!("list:{}", arch_list.join(","))
    };
    let arch_marker = out_dir.join(".cuda_arch");
    let prev_arch = std::fs::read_to_string(&arch_marker).unwrap_or_default();
    let arch_changed = prev_arch.trim() != arch_key;
    let header_mtime = header_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .max();

    let mut objs = Vec::new();
    let mut any_rebuilt = arch_changed;
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.o"));
        let needs_rebuild = arch_changed
            || match (
                std::fs::metadata(&obj).and_then(|m| m.modified()).ok(),
                std::fs::metadata(cu).and_then(|m| m.modified()).ok(),
            ) {
                (Some(o_mt), Some(c_mt)) => {
                    c_mt > o_mt || header_mtime.map_or(false, |h_mt| h_mt > o_mt)
                }
                _ => true,
            };
        if needs_rebuild {
            any_rebuilt = true;
            let mut args = vec![
                "-c".to_string(),
                "-std=c++20".to_string(),
                "-O3".to_string(),
            ];
            // Pitfall #7: Strict IEEE FP32 required for hyper-connection, GDN decay, QSA/DFlash2 RoPE,
            // attention softmax, sampling, and Shannon entropy (must NOT use --use_fast_math).
            let strict_fp32 = matches!(
                stem.as_ref(),
                "qwen4_hc"
                    | "qwen4_gdn"
                    | "qwen4_qsa"
                    | "device"
                    | "attention"
                    | "dual_ops"
                    | "dflash2"
                    | "qwen4_dflash2"
            );
            if !strict_fp32 {
                args.push("--use_fast_math".to_string());
            }
            if arch_list.is_empty() {
                args.push(format!("-arch={cuda_arch}"));
            } else {
                for a in &arch_list {
                    let compute_arch = if let Some(rest) = a.strip_prefix("sm_") {
                        format!("compute_{rest}")
                    } else {
                        a.clone()
                    };
                    args.push("-gencode".to_string());
                    args.push(format!("arch={compute_arch},code={a}"));
                }
            }
            args.extend([
                "-Xcompiler".to_string(),
                "-fPIC".to_string(),
                "-I".to_string(),
                include_dir.to_str().unwrap().to_string(),
                cu.to_str().unwrap().to_string(),
                "-o".to_string(),
                obj.to_str().unwrap().to_string(),
            ]);
            let status = Command::new(&nvcc)
                .args(&args)
                .status()
                .expect("failed to invoke nvcc");
            assert!(status.success(), "nvcc failed compiling {}", cu.display());
        }
        objs.push(obj);
    }

    if arch_changed {
        let _ = std::fs::write(&arch_marker, &arch_key);
    }

    let lib_path = out_dir.join("libbarbatos_cuda.a");
    if any_rebuilt || !lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
        let mut ar = Command::new("ar");
        ar.arg("crs").arg(&lib_path);
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("failed to invoke ar");
        assert!(status.success(), "ar failed creating libbarbatos_cuda.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=barbatos_cuda");

    for lib_dir in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ] {
        if PathBuf::from(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
