#!/usr/bin/env bash
# Clean paired slot-order matrix for the 2026-12-11 report.
#
# Runs the full owner protocol: release build, parity gate on all three fixtures,
# 8 blocks x 3 fixtures of wall-order replay (one fresh process per block), then
# scoring. The shebang makes it shell-safe: paste `bash <this file>` from zsh,
# bash, or anything else.
#
# Env overrides (defaults write into this report directory):
#   SLOT_ORDER_OUT      directory for wall-order-{fixture}-{block}.csv
#   SLOT_ORDER_SCRATCH  directory holding neb-datasets.bin + fixture trees
#   CARGO_TARGET_DIR    cargo target dir (defaults to the main checkout's warm cache)
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../../.." && pwd)"
cd "$repo"

out="${SLOT_ORDER_OUT:-$script_dir}"
scratch="${SLOT_ORDER_SCRATCH:-$repo/build/slot-order-scratch}"

# From a worktree, git-common-dir's parent is the main checkout: reuse its warm
# cargo cache instead of compiling the dependency tree cold in the worktree.
main_root="$(cd "$(git rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$main_root/node/target}"

cargo build --locked --release --manifest-path node/Cargo.toml \
  -p neb-gpuminer --features metal --example metal_combined_finish
replay="$CARGO_TARGET_DIR/release/examples/metal_combined_finish"

dataset="$scratch/neb-datasets.bin"
[ -s "$dataset" ] || { echo "missing $dataset (see README: dataset + fixture setup)" >&2; exit 1; }
for fixture in A hf-15899 rpc-23163; do
  [ -s "$scratch/$fixture/slot-0.bin" ] || { echo "missing fixture $scratch/$fixture" >&2; exit 1; }
done

echo "== parity gate =="
for entry in "A:1211001" "hf-15899:1211002" "rpc-23163:1211003"; do
  fixture="${entry%%:*}"
  seed="${entry##*:}"
  "$replay" "$dataset" "$scratch/$fixture" parity ab "$seed" 3 > /dev/null
  echo "parity $fixture: ok"
done

echo "== matrix: 8 blocks x 3 fixtures, one fresh process per block =="
seed_base=1211100
for block in 0 1 2 3 4 5 6 7; do
  order=ab
  if [ $((block % 2)) -eq 1 ]; then order=ba; fi
  for offset in 0 1 2; do
    i=$(( (block + offset) % 3 ))
    case $i in
      0) fixture=A;        repeats=68 ;;
      1) fixture=hf-15899; repeats=72 ;;
      2) fixture=rpc-23163; repeats=74 ;;
    esac
    seed=$((seed_base + 100 * i + block))
    echo "block $block order $order fixture $fixture seed $seed repeats $repeats"
    "$replay" "$dataset" "$scratch/$fixture" wall-order "$order" "$seed" "$repeats" \
      > "$out/wall-order-$fixture-$block.csv"
  done
done

echo "== scoring =="
python3 "$script_dir/score.py" "$out" --self-test
python3 "$script_dir/score.py" "$out"
echo "== done: 24 block CSVs in $out =="
