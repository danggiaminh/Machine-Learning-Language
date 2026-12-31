//! Compiles every `*.c` under `csrc/` into the static library `libmll_cpu_kernels.a`,
//! and links OpenBLAS for the `cblas_sgemm`/`cblas_dgemm` calls in `csrc/ref/matmul.c`.
//!
//! Flags come from `csrc/cflags.txt` (shared with the kernel test harness).
//! Sources under `csrc/fast/` use `csrc/cflags-fast.txt` instead; that
//! set is read only when such a source exists, and is refused off x86_64.
//! Compiler: `$MLL_CC` if set and non-empty, else `cc`. std only, no `cc` crate.
//!
//! After `ar`, the finished archive is scanned with `nm -P` (`$MLL_NM` if set,
//! else `nm`) for the forbidden undefined symbols of `tools/build_all.sh`
//! and for writable data symbols; any hit fails the build
//! (see `scan_archive_for_forbidden_symbols`).
//!
//! OpenBLAS: the machine has no `libopenblas.so` dev symlink and no `cblas.h`, so the
//! runtime soname is linked verbatim (`-l:libopenblas.so.0`) and matmul.c declares the
//! prototypes itself. The library directory is found at build time, never hard-coded:
//! 1. `$MLL_OPENBLAS_DIR` if set and non-empty (absolute, must contain `libopenblas.so.0`);
//! 2. else the `libopenblas.so.0 (<flags>) => <path>` entry of `ldconfig -p` whose flags
//!    match the target arch;
//! 3. else the build panics, naming both options.
//!
//! `cargo:rustc-link-arg` applies only to targets linked by this package (tests, examples,
//! binaries), not to crates that depend on it.
//!
//! Vulkan (lane `gpu`, `csrc/gpu/vk_matmul.c`, which declares the API itself; no SDK needed):
//! `libvulkan.so.1` is found like OpenBLAS (`$MLL_VULKAN_DIR`, else `ldconfig -p`). Found: cfg
//! `mll_vulkan` and `-l:libvulkan.so.1` for this crate and its dependents. Not found (and the
//! variable unset): a warning, and the crate is built without the lane (`src/gpu.rs` says so).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Runtime soname of OpenBLAS with the LP64 interface (32-bit `blasint`).
const OPENBLAS_SONAME: &str = "libopenblas.so.0";

/// Runtime soname of the Vulkan loader.
const VULKAN_SONAME: &str = "libvulkan.so.1";

/// `cflags.txt`/`cflags-fast.txt` format, shared with `tools/build_all.sh` and
/// the kernel test harness: one flag per line, surrounding whitespace trimmed,
/// empty lines and lines whose first non-space char is `#` skipped. No inline
/// comments; a line is never split.
fn read_cflags(path: &Path) -> Vec<String> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "mll build.rs: cannot read {}: {e} (a source under csrc/fast/ requires this file)",
            path.display()
        )
    });
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect()
}

fn collect_c_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("mll build.rs: cannot read dir {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("mll build.rs: read_dir entry error: {e}"));
        let path = entry.path();
        let ft = entry
            .file_type()
            .unwrap_or_else(|e| panic!("mll build.rs: file_type {}: {e}", path.display()));
        if ft.is_dir() {
            collect_c_sources(&path, out);
        } else if ft.is_file() && path.extension().is_some_and(|x| x == "c") {
            out.push(path);
        }
    }
}

/// Relative path from csrc with '/' replaced by "__", plus ".o".
fn object_name(csrc: &Path, src: &Path) -> String {
    let rel = src
        .strip_prefix(csrc)
        .unwrap_or_else(|_| panic!("mll build.rs: {} not under csrc", src.display()));
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    format!("{}.o", parts.join("__"))
}

fn run(cmd: &mut Command, what: &str) {
    let shown = format!("{cmd:?}");
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("mll build.rs: failed to spawn {what}: {shown}: {e}"));
    if !output.status.success() {
        panic!(
            "mll build.rs: {what} failed ({}):\n{shown}\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Arch tag that `ldconfig -p` prints for the target, as in `(libc6,x86-64)`.
fn ldconfig_arch_tag() -> Option<&'static str> {
    match env::var("CARGO_CFG_TARGET_ARCH").ok().as_deref() {
        Some("x86_64") => Some("x86-64"),
        Some("aarch64") => Some("AArch64"),
        _ => None,
    }
}

/// Directory of the first `<soname> (<flags>) => <path>` line of `ldconfig -p` output whose
/// flags contain `arch_tag` (any flags when `None`) and whose path is a file.
fn parse_ldconfig(text: &str, soname: &str, arch_tag: Option<&str>) -> Option<PathBuf> {
    for line in text.lines() {
        let Some(rest) = line.trim_start().strip_prefix(soname) else {
            continue;
        };
        // Exact soname only: the next char must be whitespace (rejects `libopenblas.so.0.3`).
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let Some((flags, path)) = rest.split_once("=>") else {
            continue;
        };
        if arch_tag.is_some_and(|tag| !flags.contains(tag)) {
            continue;
        }
        let path = Path::new(path.trim());
        if !path.is_absolute() || !path.is_file() {
            continue;
        }
        if let Some(dir) = path.parent() {
            return Some(dir.to_path_buf());
        }
    }
    None
}

/// `$<var>` when set and non-empty: an absolute directory that contains `soname`, else panic.
fn dir_from_env(var: &str, soname: &str) -> Option<PathBuf> {
    let value = env::var_os(var).filter(|v| !v.is_empty())?;
    let dir = PathBuf::from(value);
    if !dir.is_absolute() {
        panic!(
            "mll build.rs: {var}={} must be an absolute path",
            dir.display()
        );
    }
    if !dir.join(soname).is_file() {
        panic!(
            "mll build.rs: {var}={} does not contain {soname}",
            dir.display()
        );
    }
    Some(dir)
}

/// Directory of `soname` in the `ldconfig -p` cache, or the reasons it was not found.
fn dir_from_ldconfig(soname: &str) -> Result<PathBuf, String> {
    let arch_tag = ldconfig_arch_tag();
    let mut tried = Vec::new();
    // `ldconfig` can be outside PATH for non-root users (/usr/sbin); all of them read the
    // same cache, so the first one that runs decides.
    for tool in ["ldconfig", "/usr/sbin/ldconfig", "/sbin/ldconfig"] {
        match Command::new(tool).arg("-p").output() {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(dir) = parse_ldconfig(&text, soname, arch_tag) {
                    return Ok(dir);
                }
                tried.push(format!(
                    "`{tool} -p` has no '{soname} (...) => <existing file>' entry \
                     (arch tag {arch_tag:?})"
                ));
                break;
            }
            Ok(out) => tried.push(format!("`{tool} -p` failed ({})", out.status)),
            Err(e) => tried.push(format!("`{tool} -p` could not run: {e}")),
        }
    }
    Err(tried.join("\n"))
}

/// Directory passed as `-L` for `-l:libopenblas.so.0` (lookup order in the module docs).
fn find_openblas_dir() -> PathBuf {
    if let Some(dir) = dir_from_env("MLL_OPENBLAS_DIR", OPENBLAS_SONAME) {
        return dir;
    }
    dir_from_ldconfig(OPENBLAS_SONAME).unwrap_or_else(|tried| {
        panic!(
            "mll build.rs: cannot locate {OPENBLAS_SONAME} (cblas_sgemm/cblas_dgemm for \
             csrc/ref/matmul.c):\n{tried}\nInstall OpenBLAS, or set MLL_OPENBLAS_DIR to the \
             absolute directory that contains {OPENBLAS_SONAME}."
        )
    })
}

/// Directory of the Vulkan loader, `None` when the machine has none (lane `gpu` not built).
fn find_vulkan_dir() -> Option<PathBuf> {
    if let Some(dir) = dir_from_env("MLL_VULKAN_DIR", VULKAN_SONAME) {
        return Some(dir);
    }
    match dir_from_ldconfig(VULKAN_SONAME) {
        Ok(dir) => Some(dir),
        Err(tried) => {
            println!(
                "cargo:warning=mll: {VULKAN_SONAME} not found, building without the GPU lane \
                 (MLL_KERNEL_PATH=gpu): {}",
                tried.replace('\n', "; ")
            );
            None
        }
    }
}

/// Whether `name` is a forbidden undefined symbol, mirroring `FORBIDDEN_RE`
/// in `tools/build_all.sh` (`mmap` is a prefix family: `mmap`, `mmap64`, ...).
/// Ba đường vòng đều bị chặn: tiền tố `__libc_`
/// (vd `__libc_malloc` — kiểm trên tên đã lột tiền tố), tên mangled C++
/// (`_Z6mallocm`: sau `_Z`, độ dài thập phân + tên gốc — kiểm trên tên gốc),
/// và các biến thể weak đều do caller `scan_archive_for_forbidden_symbols`
/// kiểm cả loại `w`/`W` chứ không riêng `U`.
fn is_forbidden_symbol(name: &str) -> bool {
    fn base_forbidden(base: &str) -> bool {
        let mmap_family = base
            .strip_prefix("mmap")
            .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
        mmap_family
            || matches!(
                base,
                "malloc"
                    | "calloc"
                    | "realloc"
                    | "free"
                    | "aligned_alloc"
                    | "posix_memalign"
                    | "memalign"
                    | "alloca"
                    | "__builtin_alloca"
                    | "munmap"
                    | "mremap"
                    | "mprotect"
                    | "madvise"
                    | "sbrk"
            )
    }
    if base_forbidden(name) {
        return true;
    }
    // __libc_<name> aliases exported by glibc internals.
    if let Some(rest) = name.strip_prefix("__libc_")
        && base_forbidden(rest)
    {
        return true;
    }
    // Itanium mangled _Z<decimal-len><name>... — extract the leading name.
    if let Some(rest) = name.strip_prefix("_Z") {
        let digits: usize = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0
            && let Ok(len) = rest[..digits].parse::<usize>()
            && let Some(unmangled) = rest.get(digits..digits + len)
            && base_forbidden(unmangled)
        {
            return true;
        }
    }
    false
}

/// Scan the finished static archive for forbidden undefined symbols and
/// writable data symbols, failing the build on any hit.
///
/// This mirrors the `nm -P` logic of `tools/build_all.sh`: undefined
/// symbols (`U`, và weak-undefined `w`/`W`) are matched
/// against the forbidden set, symbol versions (`name@VER`) are stripped,
/// and defined writable data symbols (`B`/`b`/`D`/`d` và common `C`) are
/// rejected separately. Legitimate libc references
/// (e.g. `memcpy`, `memset`, `cblas_sgemm`) are `U` symbols outside the set
/// and pass. `nm` comes from `$MLL_NM`, else `nm` on PATH.
fn scan_archive_for_forbidden_symbols(archive: &Path) {
    let nm = env::var_os("MLL_NM")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "nm".into());
    let output = Command::new(&nm)
        .arg("-P")
        .arg(archive)
        .output()
        .unwrap_or_else(|e| {
            panic!(
                "mll build.rs: failed to run `{} -P {}`: {e}",
                nm.to_string_lossy(),
                archive.display()
            )
        });
    if !output.status.success() {
        panic!(
            "mll build.rs: `{} -P {}` failed ({}):\n--- stderr ---\n{}",
            nm.to_string_lossy(),
            archive.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut member = "<archive>".to_string();
    let mut violations: Vec<String> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        let Some(ty) = fields.next() else {
            // Single-field line: an archive/member header (`<member>.o:`).
            if name.ends_with(':') {
                member = name.to_string();
            }
            continue;
        };
        // Strip symbol versions (`name@VER`), as build_all.sh does.
        let name = name.split('@').next().unwrap_or(name);
        if matches!(ty, "U" | "w" | "W") && is_forbidden_symbol(name) {
            violations.push(format!("{member}: forbidden undefined symbol: {name}"));
        } else if matches!(ty, "B" | "b" | "D" | "d" | "C") {
            violations.push(format!("{member}: writable data symbol: {name} {ty}"));
        }
    }
    if !violations.is_empty() {
        panic!(
            "mll build.rs: forbidden/writable symbols in {} ({}):\n{}",
            archive.display(),
            violations.len(),
            violations.join("\n")
        );
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let csrc = manifest_dir.join("csrc");

    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MLL_CC");
    println!("cargo:rerun-if-env-changed=MLL_OPENBLAS_DIR");
    println!("cargo:rerun-if-env-changed=MLL_NM");
    println!("cargo:rerun-if-env-changed=MLL_VULKAN_DIR");
    println!("cargo:rustc-check-cfg=cfg(mll_vulkan)");

    // Fail before compiling any C when OpenBLAS cannot be found.
    let openblas_dir = find_openblas_dir();
    // Rerun when the ldconfig result or the chosen library may have changed.
    // Only existing paths: cargo treats a missing rerun-if-changed path as always dirty.
    for watched in [
        PathBuf::from("/etc/ld.so.cache"),
        openblas_dir.join(OPENBLAS_SONAME),
    ] {
        if watched.exists() {
            println!("cargo:rerun-if-changed={}", watched.display());
        }
    }

    let mut cflags = read_cflags(&csrc.join("cflags.txt"));
    cflags.push("-I".into());
    cflags.push(csrc.join("include").to_string_lossy().into_owned());
    cflags.push("-I".into());
    cflags.push(csrc.to_string_lossy().into_owned());

    let mut sources = Vec::new();
    collect_c_sources(&csrc, &mut sources);
    sources.sort();
    if sources.is_empty() {
        panic!(
            "mll build.rs: no *.c sources found under {}; refusing to create an empty libmll_cpu_kernels.a",
            csrc.display()
        );
    }

    // Fast lane: only when a source lives under csrc/fast/. Without one,
    // cflags-fast.txt is never read and every flag choice stays as before.
    let has_fast_source = sources.iter().any(|src| {
        src.strip_prefix(&csrc)
            .is_ok_and(|rel| rel.starts_with("fast"))
    });
    let mut cflags_fast: Vec<String> = Vec::new();
    if has_fast_source {
        let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        if target_arch != "x86_64" {
            panic!(
                "mll build.rs: sources under csrc/fast/ use x86_64 intrinsics \
                 (<immintrin.h>: AVX2/FMA/F16C) and are refused on target arch \
                 '{target_arch}' (contract; the aarch64 lane is unverified)"
            );
        }
        let fast_path = csrc.join("cflags-fast.txt");
        if !fast_path.is_file() {
            panic!(
                "mll build.rs: a source under csrc/fast/ requires the fast flag set, \
                 but {} does not exist",
                fast_path.display()
            );
        }
        println!("cargo:rerun-if-changed={}", fast_path.display());
        cflags_fast = read_cflags(&fast_path);
        cflags_fast.push("-I".into());
        cflags_fast.push(csrc.join("include").to_string_lossy().into_owned());
        cflags_fast.push("-I".into());
        cflags_fast.push(csrc.to_string_lossy().into_owned());
    }

    let cc = env::var("MLL_CC")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "cc".to_string());

    let obj_dir = out_dir.join("kobj");
    fs::create_dir_all(&obj_dir)
        .unwrap_or_else(|e| panic!("mll build.rs: cannot create {}: {e}", obj_dir.display()));

    let mut seen: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut objects = Vec::with_capacity(sources.len());
    for src in &sources {
        let name = object_name(&csrc, src);
        if let Some(prev) = seen.insert(name.clone(), src.clone()) {
            panic!(
                "mll build.rs: object name collision '{name}': {} and {}",
                prev.display(),
                src.display()
            );
        }
        let obj = obj_dir.join(&name);
        let rel = src
            .strip_prefix(&csrc)
            .unwrap_or_else(|_| panic!("mll build.rs: {} not under csrc", src.display()));
        let src_cflags = if rel.starts_with("fast") {
            &cflags_fast
        } else {
            &cflags
        };
        let mut cmd = Command::new(&cc);
        cmd.args(src_cflags).arg("-c").arg(src).arg("-o").arg(&obj);
        run(&mut cmd, "C compile");
        objects.push(obj);
    }

    let lib = out_dir.join("libmll_cpu_kernels.a");
    if lib.exists() {
        // `ar crs` appends into an existing archive; start fresh so removed kernels vanish.
        fs::remove_file(&lib)
            .unwrap_or_else(|e| panic!("mll build.rs: cannot remove {}: {e}", lib.display()));
    }
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib).args(&objects);
    run(&mut ar, "ar");
    // Post-build gate: scan the archive just
    // created — build.rs owns its path (OUT_DIR), so no search is needed.
    scan_archive_for_forbidden_symbols(&lib);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mll_cpu_kernels");
    println!("cargo:rustc-link-lib=m");
    // `-l:` takes the soname verbatim, since no `libopenblas.so` dev symlink exists.
    println!("cargo:rustc-link-search=native={}", openblas_dir.display());
    println!("cargo:rustc-link-arg=-l:{OPENBLAS_SONAME}");

    // `rustc-link-lib` (not `rustc-link-arg`) so that dependents (mll-cli) link it too; it
    // follows the static kernel library that references it.
    if let Some(dir) = find_vulkan_dir() {
        let lib = dir.join(VULKAN_SONAME);
        if lib.exists() {
            println!("cargo:rerun-if-changed={}", lib.display());
        }
        println!("cargo:rustc-cfg=mll_vulkan");
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=dylib:+verbatim={VULKAN_SONAME}");
    }
}
