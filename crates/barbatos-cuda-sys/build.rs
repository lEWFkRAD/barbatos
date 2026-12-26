#![cfg_attr(feature = "cpu-stub", allow(dead_code, unused_imports))]
use std::env;
#[cfg(not(target_os = "macos"))]
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    #[cfg(feature = "rust-kernels")]
    locate_rust_kernels();

    #[cfg(feature = "cpu-stub")]
    {
        build_cpu_stub();
    }

    #[cfg(all(not(feature = "cpu-stub"), target_os = "macos"))]
    {
        build_metal();
    }

    #[cfg(all(
        not(feature = "cpu-stub"),
        not(target_os = "macos"),
        target_env = "msvc"
    ))]
    {
        build_cuda_msvc();
    }

    #[cfg(all(
        not(feature = "cpu-stub"),
        not(target_os = "macos"),
        not(target_env = "msvc")
    ))]
    {
        build_cuda_unix();
    }
}

/// Points `src/rk` at the cubin produced by `rust-kernels/build.sh`.
#[cfg(feature = "rust-kernels")]
fn locate_rust_kernels() {
    println!("cargo:rerun-if-env-changed=BARBATOS_RK_CUBIN");
    let path = env::var("BARBATOS_RK_CUBIN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
                .join("../../rust-kernels/artifacts/barbatos_rk_device.cubin")
        });
    let path = path
        .canonicalize()
        .unwrap_or_else(|e| panic!("{}: {e}. Run rust-kernels/build.sh first.", path.display()));
    println!("cargo:rerun-if-changed={}", path.display());
    println!("cargo:rustc-env=BARBATOS_RK_CUBIN={}", path.display());
}

#[cfg(feature = "cpu-stub")]
fn build_cpu_stub() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let include_dir = workspace_root.join("cuda").join("include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut header_paths: Vec<PathBuf> = std::fs::read_dir(&include_dir)
        .expect("read cuda/include")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("barbatos_") && n.ends_with(".h"))
        })
        .collect();
    header_paths.sort();

    let mut cpp = String::with_capacity(64 * 1024);
    cpp.push_str("#include <cstddef>\n#include <cstdint>\n");
    for hp in &header_paths {
        println!("cargo:rerun-if-changed={}", hp.display());
        let name = hp.file_name().unwrap().to_str().unwrap();
        cpp.push_str(&format!("#include \"{name}\"\n"));
    }
    cpp.push_str("\nextern \"C\" {\n");

    // Collect every C-ABI `barbatos_*` / `dsv41_*` prototype across all `barbatos_*.h` headers.
    let mut seen_fns = std::collections::HashSet::<String>::new();
    for header_path in &header_paths {
        let header = std::fs::read_to_string(header_path).expect("read barbatos header");
        let mut stmt = String::new();
        let mut in_block_comment = false;
        for raw_line in header.lines() {
            let bytes = raw_line.as_bytes();
            let mut stripped = String::with_capacity(raw_line.len());
            let mut i = 0;
            while i < bytes.len() {
                if in_block_comment {
                    if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        in_block_comment = false;
                        i += 2;
                    } else {
                        i += 1;
                    }
                } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    break;
                } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    in_block_comment = true;
                    i += 2;
                } else {
                    stripped.push(bytes[i] as char);
                    i += 1;
                }
            }
            let code = stripped.trim();
            if code.is_empty() || code.starts_with('#') {
                continue;
            }
            if code.contains('{')
                || code.contains('}')
                || code.starts_with("typedef ")
                || code.starts_with("struct ")
                || code.starts_with("enum ")
            {
                stmt.clear();
                continue;
            }
            if !stmt.is_empty() {
                stmt.push(' ');
            }
            stmt.push_str(code);
            if !code.ends_with(';') {
                continue;
            }
            let decl = stmt.trim().trim_end_matches(';').trim().to_string();
            stmt.clear();

            // Only emit definitions for top-level `barbatos_*`, `dsv41_*`, or `dspark_*` declarations.
            let Some(lparen) = decl.find('(') else {
                continue;
            };
            if !decl.ends_with(')') {
                continue;
            }
            let prefix = decl[..lparen].trim();
            let Some(fn_name) = prefix.split_whitespace().last() else {
                continue;
            };
            let fn_name_clean = fn_name.trim_start_matches('*');
            if !(fn_name_clean.starts_with("barbatos_")
                || fn_name_clean.starts_with("dsv41_")
                || fn_name_clean.starts_with("dspark_"))
                || decl.contains("static ")
                || decl.contains("inline ")
                || !seen_fns.insert(fn_name_clean.to_string())
            {
                continue;
            }
            let ret_type = prefix[..prefix.len() - fn_name_clean.len()].trim();
            let body = if ret_type == "void" {
                "{}"
            } else if ret_type.contains('*') {
                if ret_type.contains("char") {
                    "{ return \"cpu-stub: CUDA unavailable\"; }"
                } else {
                    "{ return nullptr; }"
                }
            } else if fn_name_clean == "barbatos_cuda_device_count"
                || fn_name_clean == "barbatos_cuda_set_device"
            {
                "{ return 0; }"
            } else if ret_type == "int" || ret_type == "int32_t" {
                "{ return -1; }"
            } else {
                "{ return 0; }"
            };
            cpp.push_str(&decl);
            cpp.push(' ');
            cpp.push_str(body);
            cpp.push('\n');
        }
    }
    cpp.push_str("} // extern \"C\"\n");

    let stub_cpp = out_dir.join("barbatos_cpu_stub.cpp");
    let stub_obj = out_dir.join("barbatos_cpu_stub.o");
    let lib_path = out_dir.join("libbarbatos_cuda.a");
    let write_stub = std::fs::read_to_string(&stub_cpp)
        .map(|old| old != cpp)
        .unwrap_or(true);
    if write_stub {
        std::fs::write(&stub_cpp, &cpp).expect("write barbatos_cpu_stub.cpp");
    }
    if write_stub || !stub_obj.exists() || !lib_path.exists() {
        let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_string());
        let status = Command::new(&cxx)
            .args([
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-Wno-unused-parameter",
                "-I",
                include_dir.to_str().unwrap(),
                "-c",
                stub_cpp.to_str().unwrap(),
                "-o",
                stub_obj.to_str().unwrap(),
            ])
            .status()
            .expect("invoke c++ for barbatos-cuda-sys cpu-stub");
        assert!(
            status.success(),
            "c++ failed compiling barbatos_cpu_stub.cpp"
        );

        let _ = std::fs::remove_file(&lib_path);
        let status = Command::new("ar")
            .args([
                "crs",
                lib_path.to_str().unwrap(),
                stub_obj.to_str().unwrap(),
            ])
            .status()
            .expect("invoke ar for barbatos-cuda-sys cpu-stub");
        assert!(status.success(), "ar failed archiving cpu-stub");
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=barbatos_cuda");
}

#[cfg(all(not(feature = "cpu-stub"), target_os = "macos"))]
fn build_metal() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let cuda_include = workspace_root.join("cuda").join("include");
    let metal_dir = workspace_root.join("metal");
    let metal_include = metal_dir.join("include");
    let metal_src = metal_dir.join("src");
    let metal_shaders = metal_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", cuda_include.display());
    println!("cargo:rerun-if-changed={}", metal_include.display());
    println!("cargo:rerun-if-changed={}", metal_src.display());
    println!("cargo:rerun-if-changed={}", metal_shaders.display());

    // 1. Split metal/shaders/*.metal into two embedded MSL sources matching CUDA Pitfall #7:
    //    - strict IEEE FP32 (MTLMathModeSafe): 00_common + device/HC/GDN/QSA/DFlash2
    //    - fast-math (MTLMathModeFast):        00_common + 02_dense_gemv + 03_moe
    let mut shader_files: Vec<PathBuf> = std::fs::read_dir(&metal_shaders)
        .expect("read metal/shaders")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("metal"))
        .collect();
    shader_files.sort();

    let mut strict_msl = String::new();
    let mut fast_msl = String::new();
    for sf in &shader_files {
        println!("cargo:rerun-if-changed={}", sf.display());
        let name = sf.file_name().unwrap().to_string_lossy();
        let src = std::fs::read_to_string(sf).expect("read .metal shader");
        let is_common = name.starts_with("00_");
        let is_fast = matches!(name.as_ref(), "02_dense_gemv.metal" | "03_moe.metal");
        if is_common || !is_fast {
            strict_msl.push_str("\n// ---- ");
            strict_msl.push_str(&name);
            strict_msl.push_str(" ----\n");
            strict_msl.push_str(&src);
            strict_msl.push('\n');
        }
        if is_common || is_fast {
            fast_msl.push_str("\n// ---- ");
            fast_msl.push_str(&name);
            fast_msl.push_str(" ----\n");
            fast_msl.push_str(&src);
            fast_msl.push('\n');
        }
    }

    let emit_byte_array =
        |cpp: &mut String, arr_name: &str, sym_ptr: &str, sym_len: &str, data: &str| {
            cpp.push_str(&format!("static const unsigned char {arr_name}[] = {{\n"));
            for (i, b) in data.as_bytes().iter().enumerate() {
                if i % 24 == 0 {
                    cpp.push_str("  ");
                }
                cpp.push_str(&format!("{b},"));
                if i % 24 == 23 {
                    cpp.push('\n');
                }
            }
            cpp.push_str("  0\n};\n");
            cpp.push_str(&format!(
                "extern \"C\" const char* {sym_ptr} = reinterpret_cast<const char*>({arr_name});\n"
            ));
            cpp.push_str(&format!(
                "extern \"C\" const size_t {sym_len} = {};\n",
                data.len()
            ));
        };

    let shaders_cpp = out_dir.join("barbatos_metal_shaders.cpp");
    let mut cpp = String::with_capacity((strict_msl.len() + fast_msl.len()) * 5 + 512);
    cpp.push_str("#include <cstddef>\nnamespace barbatos_metal {\n");
    emit_byte_array(
        &mut cpp,
        "kShaderStrictBytes",
        "barbatos_metal_shader_strict_source",
        "barbatos_metal_shader_strict_source_len",
        &strict_msl,
    );
    emit_byte_array(
        &mut cpp,
        "kShaderFastBytes",
        "barbatos_metal_shader_fast_source",
        "barbatos_metal_shader_fast_source_len",
        &fast_msl,
    );
    cpp.push_str("} // namespace barbatos_metal\n");

    let should_write_shaders = std::fs::read_to_string(&shaders_cpp)
        .map(|existing| existing != cpp)
        .unwrap_or(true);
    if should_write_shaders {
        std::fs::write(&shaders_cpp, &cpp).expect("write barbatos_metal_shaders.cpp");
    }

    let mut header_files: Vec<PathBuf> = Vec::new();
    for dir in [&cuda_include, &metal_include] {
        for e in std::fs::read_dir(dir).expect("read include dir").flatten() {
            let p = e.path();
            if matches!(p.extension().and_then(|s| s.to_str()), Some("h" | "hpp")) {
                println!("cargo:rerun-if-changed={}", p.display());
                header_files.push(p);
            }
        }
    }
    let header_mtime = header_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .max();

    let mut mm_files: Vec<PathBuf> = std::fs::read_dir(&metal_src)
        .expect("read metal/src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("mm"))
        .collect();
    mm_files.sort();

    let mut objs = Vec::new();
    let mut any_rebuilt = false;

    let shaders_obj = out_dir.join("barbatos_metal_shaders.o");
    if should_write_shaders || !shaders_obj.exists() {
        any_rebuilt = true;
        let status = Command::new("clang++")
            .args([
                "-c",
                "-std=c++20",
                "-O2",
                "-fPIC",
                shaders_cpp.to_str().unwrap(),
                "-o",
                shaders_obj.to_str().unwrap(),
            ])
            .status()
            .expect("invoke clang++ for shader blob");
        assert!(status.success(), "clang++ failed compiling shader blob");
    }
    objs.push(shaders_obj);

    for mm in &mm_files {
        println!("cargo:rerun-if-changed={}", mm.display());
        let stem = mm.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("metal_{stem}.o"));
        let needs_rebuild = match (
            std::fs::metadata(&obj).and_then(|m| m.modified()).ok(),
            std::fs::metadata(mm).and_then(|m| m.modified()).ok(),
        ) {
            (Some(o_mt), Some(s_mt)) => s_mt > o_mt || header_mtime.is_some_and(|h_mt| h_mt > o_mt),
            _ => true,
        };
        if needs_rebuild {
            any_rebuilt = true;
            let status = Command::new("clang++")
                .args([
                    "-c",
                    "-std=c++20",
                    "-fobjc-arc",
                    "-O3",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-parameter",
                    "-I",
                    cuda_include.to_str().unwrap(),
                    "-I",
                    metal_include.to_str().unwrap(),
                    mm.to_str().unwrap(),
                    "-o",
                    obj.to_str().unwrap(),
                ])
                .status()
                .expect("invoke clang++ for Metal .mm");
            assert!(
                status.success(),
                "clang++ failed compiling {}",
                mm.display()
            );
        }
        objs.push(obj);
    }

    let lib_path = out_dir.join("libbarbatos_metal.a");
    if any_rebuilt || !lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
        let mut ar = Command::new("ar");
        ar.arg("crs").arg(&lib_path);
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("invoke ar");
        assert!(status.success(), "ar failed creating libbarbatos_metal.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=barbatos_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
}

#[cfg(not(target_os = "macos"))]
fn collect_cuda_sources(
    include_dir: &Path,
    src_dir: &Path,
) -> (Vec<PathBuf>, Vec<PathBuf>, Option<std::time::SystemTime>) {
    let mut header_files: Vec<PathBuf> = Vec::new();
    for dir in [include_dir, src_dir] {
        for p in std::fs::read_dir(dir)
            .expect("read cuda dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| matches!(p.extension().and_then(|s| s.to_str()), Some("h" | "cuh")))
        {
            header_files.push(p);
        }
    }
    header_files.sort();
    for hdr in &header_files {
        println!("cargo:rerun-if-changed={}", hdr.display());
    }

    let inkling2_enabled = env::var_os("CARGO_FEATURE_INKLING2").is_some();
    let mut cu_files: Vec<PathBuf> = std::fs::read_dir(src_dir)
        .expect("read cuda/src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cu"))
        .filter(|p| {
            if inkling2_enabled {
                return true;
            }
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            !matches!(stem, "inkling_ops" | "attention" | "dflash2")
        })
        .collect();
    cu_files.sort();

    let header_mtime = header_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .max();

    (header_files, cu_files, header_mtime)
}

#[cfg(not(target_os = "macos"))]
fn cuda_arch_flags() -> (String, Vec<String>) {
    let cuda_arch = env::var("BARBATOS_CUDA_ARCH").unwrap_or_else(|_| "sm_120a".to_string());
    let embed_ptx = env::var("BARBATOS_CUDA_EMBED_PTX")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
    let arch_list: Vec<String> = env::var("BARBATOS_CUDA_ARCH_LIST")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let arch_key = if arch_list.is_empty() {
        format!("{cuda_arch}:ptx={embed_ptx}")
    } else {
        format!("list:{}:ptx={embed_ptx}", arch_list.join(","))
    };
    let mut flags = Vec::new();
    let push_gencode = |flags: &mut Vec<String>, arch: &str| {
        let compute_arch = if let Some(rest) = arch.strip_prefix("sm_") {
            format!("compute_{rest}")
        } else {
            arch.to_string()
        };
        flags.push("-gencode".to_string());
        flags.push(format!("arch={compute_arch},code={arch}"));
        if embed_ptx && arch != compute_arch {
            flags.push("-gencode".to_string());
            flags.push(format!("arch={compute_arch},code={compute_arch}"));
        }
    };
    if arch_list.is_empty() {
        push_gencode(&mut flags, &cuda_arch);
    } else {
        for a in &arch_list {
            push_gencode(&mut flags, a);
        }
    }
    (arch_key, flags)
}

#[cfg(not(target_os = "macos"))]
fn is_strict_fp32_unit(stem: &str) -> bool {
    // Pitfall #7: Strict IEEE FP32 required for hyper-connection, GDN decay, QSA/DFlash2 RoPE,
    // attention softmax, sampling, and Shannon entropy (must NOT use --use_fast_math).
    matches!(
        stem,
        "qwen4_hc"
            | "qwen4_gdn"
            | "qwen4_nvfp4_dense"
            | "qwen4_qsa"
            | "dsv41_iq_moe"
            | "dsv41_ops"
            | "dsv41_dspark"
            | "dsv41_nvfp4_dense"
            | "glimmer_ops"
            | "glimmer_dflash2"
            | "glimmer_cublaslt"
            | "glimmer_fa2_prefill"
            | "device"
            | "attention"
            | "dual_ops"
            | "dflash2"
            | "qwen4_dflash2"
    )
}

#[cfg(not(target_os = "macos"))]
fn unit_header_mtime(
    cu: &Path,
    include_dir: &Path,
    src_dir: &Path,
) -> Option<std::time::SystemTime> {
    let mut visited = std::collections::HashSet::<PathBuf>::new();
    let mut stack = vec![cu.to_path_buf()];
    let mut max_mt: Option<std::time::SystemTime> = None;
    while let Some(path) = stack.pop() {
        let Ok(canon) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !visited.insert(canon.clone()) {
            continue;
        }
        if canon != std::fs::canonicalize(cu).unwrap_or_else(|_| cu.to_path_buf()) {
            if let Ok(mt) = std::fs::metadata(&canon).and_then(|m| m.modified()) {
                max_mt = Some(match max_mt {
                    Some(prev) => prev.max(mt),
                    None => mt,
                });
            }
        }
        let Ok(text) = std::fs::read_to_string(&canon) else {
            continue;
        };
        let parent = canon.parent().unwrap_or(src_dir);
        for line in text.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("#include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(rest) = rest.strip_prefix('"') else {
                continue;
            };
            let Some(end) = rest.find('"') else {
                continue;
            };
            let inc = &rest[..end];
            for base in [parent, include_dir, src_dir] {
                let candidate = base.join(inc);
                if candidate.is_file() {
                    stack.push(candidate);
                    break;
                }
            }
        }
    }
    max_mt
}

#[cfg(all(not(target_os = "macos"), not(target_env = "msvc")))]
fn build_cuda_unix() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let cuda_dir = workspace_root.join("cuda");
    let include_dir = cuda_dir.join("include");
    let src_dir = cuda_dir.join("src");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH_LIST");
    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_EMBED_PTX");
    println!("cargo:rerun-if-env-changed=BARBATOS_NVCC_JOBS");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", include_dir.display());

    let (_header_files, cu_files, _global_header_mtime) =
        collect_cuda_sources(&include_dir, &src_dir);
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });
    let (arch_key, arch_flags) = cuda_arch_flags();
    let arch_marker = out_dir.join(".cuda_arch");
    let prev_arch = std::fs::read_to_string(&arch_marker).unwrap_or_default();
    let arch_changed = prev_arch.trim() != arch_key;

    let mut objs = Vec::with_capacity(cu_files.len());
    let mut to_compile: Vec<(PathBuf, PathBuf, String)> = Vec::new();
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy().into_owned();
        let obj = out_dir.join(format!("{stem}.o"));
        let unit_hdr_mt = unit_header_mtime(cu, &include_dir, &src_dir);
        let needs_rebuild = arch_changed
            || match (
                std::fs::metadata(&obj).and_then(|m| m.modified()).ok(),
                std::fs::metadata(cu).and_then(|m| m.modified()).ok(),
            ) {
                (Some(o_mt), Some(c_mt)) => {
                    c_mt > o_mt || unit_hdr_mt.is_some_and(|h_mt| h_mt > o_mt)
                }
                _ => true,
            };
        if needs_rebuild {
            to_compile.push((cu.clone(), obj.clone(), stem));
        }
        objs.push(obj);
    }

    let any_rebuilt = arch_changed || !to_compile.is_empty();
    if !to_compile.is_empty() {
        let jobs = env::var("BARBATOS_NVCC_JOBS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8)
            })
            .min(to_compile.len());

        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(jobs);
            for _ in 0..jobs {
                let next_idx = &next_idx;
                let to_compile = &to_compile;
                let nvcc = &nvcc;
                let arch_flags = &arch_flags;
                let include_dir = &include_dir;
                handles.push(scope.spawn(move || loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= to_compile.len() {
                        break;
                    }
                    let (cu, obj, stem) = &to_compile[i];
                    let mut args = vec![
                        "-c".to_string(),
                        "-std=c++20".to_string(),
                        "-O3".to_string(),
                        "--compress-mode=size".to_string(),
                        "--extra-device-vectorization".to_string(),
                    ];
                    if !is_strict_fp32_unit(stem.as_str()) {
                        args.push("--use_fast_math".to_string());
                    }
                    args.extend(arch_flags.iter().cloned());
                    args.extend([
                        "-Xcompiler".to_string(),
                        "-fPIC".to_string(),
                        "-I".to_string(),
                        include_dir.to_str().unwrap().to_string(),
                        cu.to_str().unwrap().to_string(),
                        "-o".to_string(),
                        obj.to_str().unwrap().to_string(),
                    ]);
                    let status = Command::new(nvcc)
                        .args(&args)
                        .status()
                        .expect("failed to invoke nvcc");
                    assert!(status.success(), "nvcc failed compiling {}", cu.display());
                }));
            }
            for h in handles {
                h.join().expect("nvcc worker thread panicked");
            }
        });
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
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

#[cfg(all(not(target_os = "macos"), target_env = "msvc"))]
fn build_cuda_msvc() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let cuda_dir = workspace_root.join("cuda");
    let include_dir = cuda_dir.join("include");
    let src_dir = cuda_dir.join("src");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_ARCH_LIST");
    println!("cargo:rerun-if-env-changed=BARBATOS_CUDA_EMBED_PTX");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", include_dir.display());
    println!(
        "cargo:rerun-if-changed={}",
        src_dir.join("moe_mxf4.cu").display()
    );

    let cuda_path = env::var("CUDA_PATH").unwrap_or_default();
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if !cuda_path.is_empty() {
            let candidate = PathBuf::from(&cuda_path).join("bin").join("nvcc.exe");
            if candidate.exists() {
                return candidate.to_string_lossy().into_owned();
            }
        }
        "nvcc.exe".to_string()
    });

    let (_header_files, cu_files, header_mtime) = collect_cuda_sources(&include_dir, &src_dir);
    let (arch_key, arch_flags) = cuda_arch_flags();
    let arch_marker = out_dir.join(".cuda_arch");
    let prev_arch = std::fs::read_to_string(&arch_marker).unwrap_or_default();
    let arch_changed = prev_arch.trim() != arch_key;

    let mut objs = Vec::new();
    let mut any_rebuilt = arch_changed;
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.obj"));
        let needs_rebuild = arch_changed
            || match (
                std::fs::metadata(&obj).and_then(|m| m.modified()).ok(),
                std::fs::metadata(cu).and_then(|m| m.modified()).ok(),
            ) {
                (Some(o_mt), Some(c_mt)) => {
                    c_mt > o_mt || header_mtime.is_some_and(|h_mt| h_mt > o_mt)
                }
                _ => true,
            };
        if needs_rebuild {
            any_rebuilt = true;
            let mut args = vec![
                "-c".to_string(),
                "-std=c++20".to_string(),
                "-O3".to_string(),
                "--compress-mode=size".to_string(),
                "-Xcompiler".to_string(),
                "/MD".to_string(),
            ];
            if !is_strict_fp32_unit(stem.as_ref()) {
                args.push("--use_fast_math".to_string());
            }
            args.extend(arch_flags.iter().cloned());
            args.extend([
                "-I".to_string(),
                include_dir.to_str().unwrap().to_string(),
                cu.to_str().unwrap().to_string(),
                "-o".to_string(),
                obj.to_str().unwrap().to_string(),
            ]);
            let status = Command::new(&nvcc)
                .args(&args)
                .status()
                .expect("failed to invoke nvcc.exe");
            assert!(
                status.success(),
                "nvcc.exe failed compiling {}",
                cu.display()
            );
        }
        objs.push(obj);
    }

    if arch_changed {
        let _ = std::fs::write(&arch_marker, &arch_key);
    }

    let lib_path = out_dir.join("barbatos_cuda.lib");
    if any_rebuilt || !lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
        let mut lib_cmd = Command::new("lib.exe");
        lib_cmd
            .arg("/NOLOGO")
            .arg(format!("/OUT:{}", lib_path.display()));
        for obj in &objs {
            lib_cmd.arg(obj);
        }
        let status = lib_cmd.status().expect("failed to invoke lib.exe");
        assert!(
            status.success(),
            "lib.exe failed creating barbatos_cuda.lib"
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=barbatos_cuda");
    if !cuda_path.is_empty() {
        let cuda_lib = PathBuf::from(&cuda_path).join("lib").join("x64");
        if cuda_lib.exists() {
            println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
}
