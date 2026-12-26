//! Link OpenBLAS cho binary `mll`.
//!
//! `cargo:rustc-link-arg` của `mll-backend-cpu` chỉ áp cho target thuộc
//! chính crate đó (test/example/binary của backend), nên binary này phải
//! tự phát `-L <dir>` và `-l:libopenblas.so.0`. Quy tắc tìm thư mục giống
//! `mll-backend-cpu`: `$MLL_OPENBLAS_DIR` nếu đặt, else entry
//! `libopenblas.so.0 (<flags>) => <path>` khớp arch trong `ldconfig -p`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const OPENBLAS_SONAME: &str = "libopenblas.so.0";

fn ldconfig_arch_tag() -> Option<&'static str> {
    match env::var("CARGO_CFG_TARGET_ARCH").ok().as_deref() {
        Some("x86_64") => Some("x86-64"),
        Some("aarch64") => Some("AArch64"),
        _ => None,
    }
}

fn find_openblas_dir() -> PathBuf {
    if let Some(value) = env::var_os("MLL_OPENBLAS_DIR").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(value);
        if !dir.is_absolute() {
            panic!(
                "MLL_OPENBLAS_DIR={} must be an absolute path",
                dir.display()
            );
        }
        if !dir.join(OPENBLAS_SONAME).is_file() {
            panic!(
                "MLL_OPENBLAS_DIR={} does not contain {OPENBLAS_SONAME}",
                dir.display()
            );
        }
        return dir;
    }

    let arch_tag = ldconfig_arch_tag();
    let mut tried = Vec::new();
    for tool in ["ldconfig", "/usr/sbin/ldconfig", "/sbin/ldconfig"] {
        match Command::new(tool).arg("-p").output() {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let Some(rest) = line.trim_start().strip_prefix(OPENBLAS_SONAME) else {
                        continue;
                    };
                    if !rest.starts_with(char::is_whitespace) {
                        continue;
                    }
                    if arch_tag.is_some_and(|tag| !line.contains(tag)) {
                        continue;
                    }
                    let Some((_, path)) = rest.split_once("=>") else {
                        continue;
                    };
                    let path = Path::new(path.trim());
                    if path.is_absolute() && path.is_file() {
                        return path.parent().unwrap().to_path_buf();
                    }
                }
                tried.push(format!(
                    "`{tool} -p` has no '{OPENBLAS_SONAME} (...) => <existing file>' entry (arch tag {arch_tag:?})"
                ));
                break;
            }
            Ok(out) => tried.push(format!("`{tool} -p` failed ({})", out.status)),
            Err(e) => tried.push(format!("`{tool} -p` could not run: {e}")),
        }
    }
    panic!(
        "mll-cli: cannot locate {OPENBLAS_SONAME}. Install OpenBLAS, or set \
         MLL_OPENBLAS_DIR to the absolute directory that contains it.\n{}",
        tried.join("\n")
    );
}

fn main() {
    // Như backend: cài/gỡ OpenBLAS xong mà env không đổi vẫn
    // phải chạy lại build script để tìm thư mục mới.
    let watched = PathBuf::from("/etc/ld.so.cache");
    if watched.exists() {
        println!("cargo:rerun-if-changed={}", watched.display());
    }
    println!("cargo:rerun-if-env-changed=MLL_OPENBLAS_DIR");
    let dir = find_openblas_dir();
    let lib = dir.join(OPENBLAS_SONAME);
    if lib.exists() {
        println!("cargo:rerun-if-changed={}", lib.display());
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-l:{OPENBLAS_SONAME}");
}
