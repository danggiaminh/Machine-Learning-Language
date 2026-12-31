#!/usr/bin/env bash
# Run every cargo test of the workspace and check the number of passed tests
# against a floor. All output goes to $MLL_BUILD_DIR.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

if [[ -z "${MLL_BUILD_DIR:-}" ]]; then
    echo "test_all: error: MLL_BUILD_DIR is not set; set it to a build directory outside the repo" >&2
    exit 2
fi

# Canonicalize so '.', '..' and symlinks cannot smuggle an in-repo build dir
# past later PASS/FAIL reporting (it must be outside the repo).
REPO_ABS="$(realpath -m -- "$PWD")"
BUILD_ABS="$(realpath -m -- "$MLL_BUILD_DIR")"
case "$BUILD_ABS/" in
    "$REPO_ABS"|"$REPO_ABS"/*)
        echo "test_all: error: MLL_BUILD_DIR=$MLL_BUILD_DIR resolves inside the repo ($BUILD_ABS); it must be outside the repo" >&2
        exit 2
        ;;
esac
MLL_BUILD_DIR="$BUILD_ABS"

MLL_JOBS="${MLL_JOBS:-2}"
export MLL_BUILD_DIR
export CARGO_TARGET_DIR="$MLL_BUILD_DIR/cargo"
LOG_DIR="$MLL_BUILD_DIR/logs"
mkdir -p "$LOG_DIR"

# Count floor: rc==0 alone would PASS even if most tests were deleted or
# auto-skipped, so the run must also report at least this many passed tests.
# The floor is the measured count of the current tree; raise it when tests are
# added, lower it only with a recorded reason along with the deletion. Suites
# with harness = false print no `test result:` line and are outside this count.
CARGO_TEST_FLOOR=2085

cargo_rc=0
# --no-fail-fast: a failing test binary must not hide the binaries after it.
cargo test --workspace --features fault-injection --offline --locked --no-fail-fast -j "$MLL_JOBS" \
    > "$LOG_DIR/test_cargo.log" 2>&1 || cargo_rc=$?

# Cargo count floor: sum `passed` over every `test result: ...` line (each test binary
# prints one; doc-tests line included when present). A log with NO such line counts 0.
cargo_count="$(awk '/^test result:/ { for (i = 1; i <= NF; i++) if ($i == "passed;") { s += $(i - 1) } } END { print s + 0 }' "$LOG_DIR/test_cargo.log")"
cargo_count="${cargo_count:-0}"
echo "test_all: cargo tests passed=$cargo_count floor=$CARGO_TEST_FLOOR log=$LOG_DIR/test_cargo.log"
if [[ "$cargo_count" -lt "$CARGO_TEST_FLOOR" ]]; then
    echo "test_all: FAIL: cargo passed=$cargo_count < floor $CARGO_TEST_FLOOR (tests deleted/skipped? see $LOG_DIR/test_cargo.log)" >&2
    cargo_rc=1
fi

echo "test_all: cargo=$cargo_rc"

if [[ "$cargo_rc" -eq 0 ]]; then
    echo "TEST_ALL: PASS"
    exit 0
fi
echo "TEST_ALL: FAIL"
exit 1
