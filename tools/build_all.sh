#!/usr/bin/env bash
# Build the cargo workspace, compile every C kernel file standalone,
# and check forbidden symbols. All output goes to
# $MLL_BUILD_DIR; nothing is written into the repo.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

if [[ -z "${MLL_BUILD_DIR:-}" ]]; then
    echo "build_all: error: MLL_BUILD_DIR is not set; set it to a build directory outside the repo" >&2
    exit 2
fi

# Canonicalize so '.', '..' and symlinks cannot smuggle an in-repo build dir
# past later PASS/FAIL reporting (it must be outside the repo).
REPO_ABS="$(realpath -m -- "$PWD")"
BUILD_ABS="$(realpath -m -- "$MLL_BUILD_DIR")"
case "$BUILD_ABS/" in
    "$REPO_ABS"|"$REPO_ABS"/*)
        echo "build_all: error: MLL_BUILD_DIR=$MLL_BUILD_DIR resolves inside the repo ($BUILD_ABS); it must be outside the repo" >&2
        exit 2
        ;;
esac
MLL_BUILD_DIR="$BUILD_ABS"

MLL_JOBS="${MLL_JOBS:-2}"
MLL_CC="${MLL_CC:-cc}"
export MLL_BUILD_DIR
export CARGO_TARGET_DIR="$MLL_BUILD_DIR/cargo"
LOG_DIR="$MLL_BUILD_DIR/logs"
KOBJ_DIR="$MLL_BUILD_DIR/kobj"
CSRC="crates/mll-backend-cpu/csrc"
mkdir -p "$LOG_DIR" "$KOBJ_DIR"

errors=0

# 1. cargo build
cargo_rc=0
cargo build --workspace --all-targets --offline --locked -j "$MLL_JOBS" \
    > "$LOG_DIR/build_all.log" 2>&1 || cargo_rc=$?
echo "build_all: cargo build rc=$cargo_rc log=$LOG_DIR/build_all.log"
if [[ "$cargo_rc" -ne 0 ]]; then
    errors=$((errors + 1))
fi

# 2. Optional tools: run only when present, never silently skipped.
#    Results are informational and do not count as errors.
if cargo fmt --version > /dev/null 2>&1; then
    fmt_rc=0
    cargo fmt --all -- --check > "$LOG_DIR/build_fmt.log" 2>&1 || fmt_rc=$?
    echo "build_all: INFO: cargo fmt --check rc=$fmt_rc log=$LOG_DIR/build_fmt.log"
else
    echo "SKIPPED: cargo fmt"
fi
if cargo clippy --version > /dev/null 2>&1; then
    clippy_rc=0
    cargo clippy --workspace --all-targets --offline --locked -j "$MLL_JOBS" \
        > "$LOG_DIR/build_clippy.log" 2>&1 || clippy_rc=$?
    echo "build_all: INFO: cargo clippy rc=$clippy_rc log=$LOG_DIR/build_clippy.log"
else
    echo "SKIPPED: cargo clippy"
fi

# 3. Compile each .c standalone with flags from cflags.txt. Same format as
#    crates/mll-backend-cpu/build.rs read_cflags: one flag per line, surrounding
#    whitespace trimmed, empty lines and lines starting with '#' (after trimming)
#    skipped; no inline comments, a line is never split.
CFLAGS=()
while IFS= read -r flag || [[ -n "$flag" ]]; do
    flag="${flag#"${flag%%[![:space:]]*}"}"
    flag="${flag%"${flag##*[![:space:]]}"}"
    [[ -z "$flag" || "$flag" == \#* ]] && continue
    CFLAGS+=("$flag")
done < "$CSRC/cflags.txt"

# Fast lane: sources under $CSRC/fast/ compile with cflags-fast.txt
# instead. Read only when such a source exists; without one the flag choice
# is exactly as before. Same format as cflags.txt above.
CFLAGS_FAST=()
HAS_FAST=0
if [[ -d "$CSRC/fast" ]]; then
    while IFS= read -r -d '' fast_src; do
        HAS_FAST=1
        break
    done < <(find "$CSRC/fast" -type f -name '*.c' -print0)
fi
if [[ "$HAS_FAST" -eq 1 ]]; then
    if [[ ! -f "$CSRC/cflags-fast.txt" ]]; then
        echo "build_all: error: a source under $CSRC/fast/ requires $CSRC/cflags-fast.txt, which does not exist" >&2
        exit 2
    fi
    while IFS= read -r flag || [[ -n "$flag" ]]; do
        flag="${flag#"${flag%%[![:space:]]*}"}"
        flag="${flag%"${flag##*[![:space:]]}"}"
        [[ -z "$flag" || "$flag" == \#* ]] && continue
        CFLAGS_FAST+=("$flag")
    done < "$CSRC/cflags-fast.txt"
fi

# Allocation and mapping calls that kernels must not use.
FORBIDDEN_RE='^(malloc|calloc|realloc|free|aligned_alloc|posix_memalign|memalign|alloca|__builtin_alloca|mmap[A-Za-z0-9_]*|munmap|mremap|mprotect|madvise|sbrk)$'
FORBIDDEN_GREP='malloc|calloc|realloc|free|aligned_alloc|posix_memalign|memalign|alloca|__builtin_alloca|mmap|munmap|mremap|mprotect|madvise|sbrk'

# Normalization shared by both nm scans: strip @VER, __libc_ prefix, and the
# leading name of an Itanium-mangled symbol (_Z<len><name>...), so aliases
# like __libc_malloc or _Z6mallocm cannot slip past FORBIDDEN_RE
# (mirrored in crates/mll-backend-cpu/build.rs).
normalize_symbol() {
    awk '{
        sub(/@.*/, "", $1); name = $1
        sub(/^__libc_/, "", name)
        if (name ~ /^_Z[0-9]+/) {
            rest = substr(name, 3)
            digits = rest; sub(/[^0-9].*$/, "", digits)
            len = digits + 0
            if (len > 0) name = substr(rest, length(digits) + 1, len)
        }
        print name
    }'
}

compile_errors=0
symbol_violations=0
c_count=0
have_nm=1
if ! command -v nm > /dev/null 2>&1; then
    echo "build_all: error: nm not found; cannot check forbidden symbols"
    have_nm=0
    errors=$((errors + 1))
fi

SYM_LOG="$LOG_DIR/build_symcheck.log"
: > "$SYM_LOG"

while IFS= read -r -d '' src; do
    c_count=$((c_count + 1))
    rel="${src#"$CSRC"/}"
    obj="$KOBJ_DIR/${rel%.c}.o"
    clog="$LOG_DIR/kobj/${rel%.c}.log"
    mkdir -p "$(dirname "$obj")" "$(dirname "$clog")"
    # fast/ sources take the fast flag set, everything else the ref set.
    case "$rel" in
        fast/*) src_cflags=("${CFLAGS_FAST[@]}") ;;
        *)      src_cflags=("${CFLAGS[@]}") ;;
    esac
    rc=0
    "$MLL_CC" "${src_cflags[@]}" -I "$CSRC/include" -I "$CSRC" -c "$src" -o "$obj" \
        > "$clog" 2>&1 || rc=$?
    echo "build_all: cc $rel rc=$rc log=$clog"
    if [[ "$rc" -ne 0 ]]; then
        compile_errors=$((compile_errors + 1))
        continue
    fi
    if [[ "$have_nm" -eq 1 ]]; then
        # nm -P: "name type [value size]"; strip symbol versions (name@VER).
        nm_out="$(nm -P "$obj" 2>> "$SYM_LOG")" || {
            echo "$rel: nm failed" >> "$SYM_LOG"
            symbol_violations=$((symbol_violations + 1))
            continue
        }
        bad_u="$(printf '%s\n' "$nm_out" | awk '$2 == "U" || $2 == "w" || $2 == "W"' | normalize_symbol \
            | grep -E "$FORBIDDEN_RE" || true)"
        bad_d="$(printf '%s\n' "$nm_out" | awk '$2 ~ /^[BbDdC]$/ { print $1 " " $2 }' || true)"
        for line in $bad_u; do
            echo "$rel: forbidden undefined symbol: $line" >> "$SYM_LOG"
            symbol_violations=$((symbol_violations + 1))
        done
        if [[ -n "$bad_d" ]]; then
            while IFS= read -r line; do
                echo "$rel: writable data symbol: $line" >> "$SYM_LOG"
                symbol_violations=$((symbol_violations + 1))
            done <<< "$bad_d"
        fi
    fi
done < <(find "$CSRC" -type f -name '*.c' -print0 | sort -z)

# No .c file means nothing was checked: never report PASS.
if [[ "$c_count" -eq 0 ]]; then
    echo "build_all: error: no .c files under $CSRC"
    errors=$((errors + 1))
fi

# 4. Source grep on .c and .h.
while IFS= read -r -d '' f; do
    hits="$(grep -nwE "$FORBIDDEN_GREP" "$f" || true)"
    if [[ -n "$hits" ]]; then
        while IFS= read -r line; do
            echo "${f#"$CSRC"/}:$line" >> "$SYM_LOG"
            symbol_violations=$((symbol_violations + 1))
        done <<< "$hits"
    fi
done < <(find "$CSRC" -type f \( -name '*.c' -o -name '*.h' \) -print0 | sort -z)

echo "build_all: compile_errors=$compile_errors forbidden_symbols=$symbol_violations c_files=$c_count log=$SYM_LOG"
errors=$((errors + compile_errors + symbol_violations))

if [[ "$errors" -eq 0 ]]; then
    echo "BUILD_ALL: PASS"
    exit 0
fi
echo "BUILD_ALL: FAIL ($errors)"
exit 1
