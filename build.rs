use std::{
    path::{Path, PathBuf},
    process::Command,
};

fn find_cuda_root() -> PathBuf {
    for key in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(val) = std::env::var_os(key) {
            let p = PathBuf::from(val);
            if p.exists() {
                return p;
            }
        }
    }
    if !cfg!(windows) {
        let default = PathBuf::from("/usr/local/cuda");
        if default.exists() {
            return default;
        }
    }
    panic!("CUDA toolkit not found: set CUDA_PATH (or CUDA_HOME) to your CUDA 12.x installation");
}

fn compile_ptx(
    nvcc: &Path,
    host_compiler: Option<&Path>,
    arch: &str,
    src: &Path,
    out_dir: &Path,
    ptx_name: &str,
    hdr_name: &str,
    symbol: &str,
) {
    let ptx = out_dir.join(ptx_name);
    let mut cmd = Command::new(nvcc);
    if let Some(host) = host_compiler {
        if let Some(parent) = host.parent() {
            cmd.arg("-ccbin").arg(parent);
        }
        if let Some(tool) = host
            .ancestors()
            .find(|p| p.join("include/vector").is_file())
        {
            cmd.env(
                "INCLUDE",
                format!(
                    "{};{}",
                    tool.join("include").display(),
                    std::env::var("INCLUDE").unwrap_or_default()
                ),
            );
        }
    }
    let output = cmd
        .args([
            "--ptx",
            "--std=c++17",
            "--fmad=false",
            "--prec-div=true",
            "--prec-sqrt=true",
        ])
        .arg(format!("--gpu-architecture=compute_{arch}"))
        .arg(src)
        .arg("-o")
        .arg(&ptx)
        .output()
        .expect("Failed to invoke nvcc for AOT PTX compilation");
    assert!(
        output.status.success(),
        "PTX compilation failed for {}:\n{}",
        src.display(),
        String::from_utf8_lossy(&output.stderr)
    );

    let ptx_bytes = std::fs::read(&ptx).expect("read compiled PTX");
    let mut header = String::with_capacity(ptx_bytes.len() * 4 + 128);
    header.push_str(&format!(
        "static const unsigned char {symbol}_bytes[] = {{\n"
    ));
    for chunk in ptx_bytes.chunks(24) {
        for &b in chunk {
            use std::fmt::Write;
            let _ = write!(header, "{b},");
        }
        header.push('\n');
    }
    header.push_str(&format!(
        "0\n}};\nstatic const char* const {symbol} = reinterpret_cast<const char*>({symbol}_bytes);\n"
    ));
    std::fs::write(out_dir.join(hdr_name), header).expect("write embedded PTX header");
}

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));

    let torch = PathBuf::from(
        std::env::var_os("LIBTORCH")
            .expect("LIBTORCH must point to a CUDA-enabled LibTorch 2.8.x directory"),
    );
    let cuda = find_cuda_root();

    let arch = std::env::var("MOVEDARIG_CUDA_ARCH").unwrap_or_else(|_| "75".to_owned());
    assert!(
        (2..=3).contains(&arch.len()) && arch.bytes().all(|b| b.is_ascii_digit()),
        "MOVEDARIG_CUDA_ARCH must be a 2- or 3-digit SM number (e.g. 75, 86, 89, 90, 120), got '{arch}'"
    );

    let host_compiler = std::env::var_os("MOVEDARIG_CUDA_HOST_COMPILER")
        .map(PathBuf::from)
        .or_else(|| {
            if cfg!(windows) {
                std::env::split_paths(&std::env::var_os("PATH")?)
                    .map(|p| p.join("cl.exe"))
                    .find(|p| p.is_file())
            } else {
                None
            }
        });

    let nvcc = cuda.join(if cfg!(windows) {
        "bin/nvcc.exe"
    } else {
        "bin/nvcc"
    });

    compile_ptx(
        &nvcc,
        host_compiler.as_deref(),
        &arch,
        &root.join("src/kernels/model.cu"),
        &out_dir,
        "model.ptx",
        "model_ptx.h",
        "model_ptx",
    );
    compile_ptx(
        &nvcc,
        host_compiler.as_deref(),
        &arch,
        &root.join("src/kernels/nocs_raster.cu"),
        &out_dir,
        "nocs_raster.ptx",
        "nocs_raster_ptx.h",
        "nocs_raster_ptx",
    );
    compile_ptx(
        &nvcc,
        host_compiler.as_deref(),
        &arch,
        &root.join("src/kernels/nocs_ops.cu"),
        &out_dir,
        "nocs_ops.ptx",
        "nocs_ops_ptx.h",
        "nocs_ops_ptx",
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .warnings(false)
        .include(torch.join("include"))
        .include(torch.join("include/torch/csrc/api/include"))
        .include(cuda.join("include"))
        .include(&out_dir)
        .file(root.join("src/kernels/bridge.cpp"));

    if cfg!(windows) {
        if let Some(host) = &host_compiler {
            build.compiler(host);
            if let Some(tool) = host
                .ancestors()
                .find(|p| p.join("include/vector").is_file())
            {
                build.include(tool.join("include"));
            }
        }
        build
            .flag("/std:c++17")
            .flag("/EHsc")
            .flag("/MD")
            .flag("/bigobj");
    } else {
        build
            .flag("-std=c++17")
            .define("_GLIBCXX_USE_CXX11_ABI", "1");
    }

    build.compile("movedarig_cuda_kernels");

    println!(
        "cargo:rustc-link-search=native={}",
        torch.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=c10_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    // Preserve torch_cuda's static ATen backend registration in Windows executables.
    if cfg!(windows) {
        println!("cargo:rustc-link-arg=/INCLUDE:?warp_size@cuda@at@@YAHXZ");
    }
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join(if cfg!(windows) {
            "lib/x64"
        } else {
            "lib64/stubs"
        })
        .display()
    );
    println!("cargo:rustc-link-lib=dylib=cuda");

    println!("cargo:rerun-if-changed=src/kernels");
    for key in [
        "LIBTORCH",
        "CUDA_PATH",
        "CUDA_HOME",
        "MOVEDARIG_CUDA_ARCH",
        "MOVEDARIG_CUDA_HOST_COMPILER",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
}
