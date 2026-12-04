#!/bin/bash
# Build and run the SVE forwarding / retain probes. Usage: ./run.sh [cpu]   (cpu to pin to, default 1)
set -u
CPU=${1:-1}
RUSTC=${RUSTC:-rustc}
FLAGS="--edition 2021 -O -Ccodegen-units=1 -Ctarget-feature=+sve"
cd "$(dirname "$0")"
mkdir -p out

echo "### environment"
uname -srm
lscpu | grep -E "Model name|Vendor ID|^CPU\(s\)|MHz" || true
grep -m1 -E "CPU implementer" /proc/cpuinfo; grep -m1 -E "CPU part" /proc/cpuinfo
echo "sve flags: $(grep -m1 Features /proc/cpuinfo | grep -oE '\bsve[a-z0-9]*' | tr '\n' ' ')"
echo "sve default vector length (bytes): $(cat /proc/sys/abi/sve_default_vector_length 2>/dev/null || echo n/a)"
$RUSTC -vV

echo; echo "### build"
$RUSTC $FLAGS fwd.rs -o out/fwd || exit 1
$RUSTC $FLAGS --test probe.rs -o out/probe || exit 1
$RUSTC $FLAGS --test --cfg mode0_only probe.rs -o out/probe0 || exit 1

echo; echo "### correctness (all MODEs vs scalar)"
./out/probe --test-threads 1 check 2>&1 | grep -E "test result|panicked|FAILED"

echo; echo "### codegen of LLVM's Phase A (mode0_only build): instructions right before the mask st1b"
for f in "ns_iter_inner.*whole_u64" "6framed"; do
  s=$(nm out/probe0 | grep -E "$f" | awk '{print $3}' | head -1)
  label=$( [ "$f" = 6framed ] && echo 'noinline (framed)    ' || echo 'inline (bench closure)')
  seq=$(objdump -d --no-show-raw-insn --disassemble="$s" out/probe0 | grep -B2 -E '\sst1b\s+\{z0\.b\}' | awk '{print $2, $3}' | tr '\n' ';' | sed 's/--;/ | /g')
  echo "  $label: $seq"
done

echo; echo "### pure-asm forwarding chain"
taskset -c "$CPU" ./out/fwd

bench() { # env... -> ns/iter
  env "$@" taskset -c "$CPU" ./out/probe --bench --exact --test-threads 1 whole_u64 2>&1 | grep -oE 'bench: *[0-9,.]+ ns/iter \(\+/- [0-9,.]+\)' | sed 's/bench: *//'
}
echo; echo "### retain whole_u64, mode0_only build (LLVM Phase A only), 3 runs each"
for form in INLINE CALL; do
  r=""; for i in 1 2 3; do r="$r | $(env FORM=$form taskset -c "$CPU" ./out/probe0 --bench --exact --test-threads 1 whole_u64 2>&1 | grep -oE 'bench: *[0-9,.]+ ns/iter \(\+/- [0-9,.]+\)' | sed 's/bench: *//')"; done
  printf '%-22s %s\n' "FORM=$form" "$r"
done

echo; echo "### retain whole_u64 (10000 x u64, all kept), 3 runs each"
for spec in "MODE=9 FORM=INLINE" "MODE=9 FORM=CALL" "MODE=0 FORM=INLINE" "MODE=0 FORM=CALL" \
            "MODE=5 FORM=INLINE" "MODE=5 FORM=CALL" "MODE=7 FORM=INLINE" "MODE=7 FORM=CALL"; do
  r=""; for i in 1 2 3; do r="$r | $(bench $spec)"; done
  printf '%-22s %s\n' "$spec" "$r"
done

echo; echo "### code-placement control: MODE 5 + k nops before st1b (FORM=CALL)"
for k in $(seq 0 15); do
  printf 'nops=%-2s %s\n' $k "$(bench MODE=$((100 + k)) FORM=CALL)"
done
