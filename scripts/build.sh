#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the offline replay tools in a separate checkout of Basalt v0.7.2.
set -euo pipefail

rev=c696074aa19b348df8efcdf2ce5da31f3a61293e
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
patch="$root/patches/basalt-kv.patch"
if [[ $# -lt 1 || $1 == -h || $1 == --help ]]; then
    echo 'Usage: bash scripts/build.sh PATH_TO_BASALT [--apply-only | CMake configure options...]'
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi
src=$(cd -- "$1" && pwd -P)
shift
if [[ $(git -C "$src" rev-parse --show-toplevel) != "$src" ||
      $(git -C "$src" rev-parse HEAD) != "$rev" ]]; then
    echo "Expected a Basalt checkout at $rev in $src" >&2
    exit 2
fi

# Only apply to a clean checkout. Rebuilding with this patch already in place is safe.
if git -C "$src" apply --check --reverse "$patch" 2>/dev/null; then
    echo 'Basalt KV patch already present.'
else
    if [[ -n $(git -C "$src" status --porcelain --untracked-files=normal) ]]; then
        echo 'Use a separate clean checkout. Existing changes were left untouched.' >&2
        exit 2
    fi
    git -C "$src" apply --check "$patch"
    git -C "$src" apply "$patch"
fi

if [[ ${1:-} == --apply-only ]]; then exit 0; fi
build="$src/build-ledger"
cmake -S "$src" -B "$build" -G Ninja -DBASALT_MODELS=qwen4exp \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "$@"
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" \
    --target basalt record_kv_test kv_arena_test
ctest --test-dir "$build" -R '^(record_kv_test|kv_arena_test|version_flag_test|list_flags_test)$' \
    --no-tests=error --output-on-failure
printf 'Binary: %s/bin/basalt\n' "$src"
