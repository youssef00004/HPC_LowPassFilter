#!/usr/bin/env bash
# Run seq / OpenMP / MPI REPS times per configuration and write every single run
# to results/results.csv. plot.py computes the medians.
#   Part 1: kernel 3x3 on every benchmark image (IMAGES).
#   Part 2 (bonus): kernel sizes KSIZES_EXTRA on a subset of images (IMAGES_EXTRA).
# Usage: bash scripts/benchmark.sh   (after build.sh and make_inputs.py)
set -e
cd "$(dirname "$0")/.."

REPS=${REPS:-5}
COUNTS=${COUNTS:-"1 2 4 8 16 32"}     # up to 2x the logical cores of the test machine
IMAGES=${IMAGES:-"lena.png odd_1001x777.png lena_1024.png lena_2048.png lena_4096.png lena_8192.png"}
KSIZES_EXTRA=${KSIZES_EXTRA:-"5 7 9 15"}
IMAGES_EXTRA=${IMAGES_EXTRA:-"lena.png lena_2048.png lena_4096.png"}
EXE=""; [[ -f bin/lpf_seq.exe ]] && EXE=".exe"
OUT=data/output/bench_tmp.bmp          # BMP: fastest to write; IO is not timed anyway
CSV=results/results.csv
mkdir -p results data/output          # data/output is not in git: create it so OUT can be written

echo "image,version,w,h,c,workers,ksize,run,total_ms,compute_ms" > "$CSV"

record() {   # $1 = image, $2 = run, rest = command
    local img=$1 run=$2; shift 2
    local line
    local output
    output=$("$@") || { echo "FAILED (exit code $?): $*" >&2; exit 1; }   # a failed run must stop the benchmark
    line=$(grep '^RESULT' <<< "$output") || { echo "FAILED (no RESULT line): $*" >&2; exit 1; }
    # RESULT <version> <w> <h> <c> <workers> <total_ms> <compute_ms> <ksize>
    read -r _ ver w h c n tot comp k <<< "$line"
    echo "$img,$ver,$w,$h,$c,$n,$k,$run,$tot,$comp" >> "$CSV"
    echo "  $img k=$k $ver n=$n run=$run total=${tot}ms compute=${comp}ms"
}

bench() {    # $1 = images, $2 = kernel sizes
    for img in $1; do
        in=data/input/$img
        [[ -f $in ]] || { echo "missing $in (run make_inputs.py)"; exit 1; }
        for k in $2; do
            echo "== $img kernel ${k}x${k}"
            # Repetitions are the outer loop so slow drift (thermals) spreads over all configs.
            for run in $(seq 1 "$REPS"); do
                record "$img" "$run" ./bin/lpf_seq$EXE "$in" "$OUT" "$k"
                for n in $COUNTS; do
                    record "$img" "$run" ./bin/lpf_omp$EXE "$in" "$OUT" "$n" "$k"
                    record "$img" "$run" mpiexec -n "$n" ./bin/lpf_mpi$EXE "$in" "$OUT" "$k"
                done
            done
        done
    done
}

bench "$IMAGES" 3
bench "$IMAGES_EXTRA" "$KSIZES_EXTRA"
rm -f "$OUT"
echo "Wrote $CSV"
