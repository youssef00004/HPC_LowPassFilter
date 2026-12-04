# HPC Project: Parallel Low Pass Filter (blur) in C++

Three separate versions of a k x k averaging (box) blur, sharing one per-row convolution routine.
The kernel size is 3x3 by default; any odd size can be given at run time (bonus):

| Program | Parallelism | Command |
|---|---|---|
| `lpf_seq` | none (baseline) | `lpf_seq <input> <output> [ksize]` |
| `lpf_omp` | OpenMP threads, rows split statically | `lpf_omp <input> <output> <threads> [ksize]` |
| `lpf_mpi` | MPI processes, Scatterv + halo exchange + Gatherv | `mpiexec -n <P> lpf_mpi <input> <output> [ksize]` |

`ksize` = kernel width/height, an odd number >= 1 (default 3). Every weight is 1/ksize².

- Any image size and 1/2/3/4 channels (gray, gray+alpha, RGB, RGBA). Every channel is filtered.
- Borders: **border replication** (coordinates are clamped to the image).
- Input formats: anything `stb_image` reads (png, jpg, bmp, tga, ...). Output format comes from the extension: `.png`, `.jpg`/`.jpeg`, `.bmp` (default png).
- The thread count (OpenMP) and process count (MPI) are given at run time.
- Only image reading/writing uses an external library (`include/stb_image.h`, `include/stb_image_write.h`, public domain, from https://github.com/nothings/stb).

## Layout

```
include/     stb_image.h, stb_image_write.h
src/         common.h (IO, kernel, filterRow), lpf_seq.cpp, lpf_omp.cpp, lpf_mpi.cpp
scripts/     build.sh, build.bat, make_inputs.py, verify.py, benchmark.sh, plot.py
data/input/  test images (lena.png + generated ones)
data/output/ blurred sample outputs
results/     results.csv (all runs), results_median.csv, tables.md, verify.md, charts
HANDOFF.md   everything needed to write the report
```

## Requirements

- **Windows (as tested):** MSYS2 UCRT64 with `g++` (`pacman -S mingw-w64-ucrt-x86_64-gcc`),
  the MS-MPI headers/import lib (`pacman -S mingw-w64-ucrt-x86_64-msmpi`), and the
  **MS-MPI runtime** (`msmpisetup.exe` from Microsoft, which provides `mpiexec`).
- **Linux:** `g++`, and OpenMPI (`sudo apt install libopenmpi-dev openmpi-bin`) or MPICH.
- Tooling only (not the filter): Python 3 with `numpy scipy pillow matplotlib pandas`.

## Build

```bash
# MSYS2 UCRT64 shell or Linux
bash scripts/build.sh
```
```bat
:: Windows cmd, with C:\msys64\ucrt64\bin on PATH
scripts\build.bat
```
Both compile with `-O2 -std=c++17`, plus `-fopenmp` for OpenMP, and link `msmpi` (Windows) or use `mpicxx` (Linux/MSYS2) for MPI.
Binaries go to `bin/`.

> On Windows, if you run the `.exe` files from cmd/PowerShell, `C:\msys64\ucrt64\bin` must be on `PATH`
> (for `libgomp-1.dll`, `libstdc++-6.dll`). Put it **after** your normal Python on PATH, or the MSYS2 Python is picked up.

## Run

```bash
./bin/lpf_seq data/input/lena.png data/output/lena_blur_seq.png
./bin/lpf_omp data/input/lena.png data/output/lena_blur_omp.png 8
mpiexec -n 4 ./bin/lpf_mpi data/input/lena.png data/output/lena_blur_mpi.png
# bonus: 7x7 kernel
./bin/lpf_omp data/input/lena.png data/output/lena_blur7_omp.png 8 7
mpiexec -n 4 ./bin/lpf_mpi data/input/lena.png data/output/lena_blur7_mpi.png 7
```
(`mpirun -np 4` on Linux.)

Example output:
```
Sequential: 512x512, 4 channel(s), kernel 3x3, filter time 8.672 ms
RESULT seq 512 512 4 1 8.672 8.672 3
OpenMP (8 threads): 1001x777, 3 channel(s), kernel 7x7, filter time 22.294 ms
RESULT omp 1001 777 3 8 22.294 22.294 7
MPI (5 processes): 1001x777, 3 channel(s), kernel 7x7, total 32.903 ms, compute (max over ranks) 31.905 ms
RESULT mpi 1001 777 3 5 32.903 31.905 7
```
The `RESULT` line is `RESULT <version> <w> <h> <channels> <threads_or_procs> <total_ms> <compute_ms> <ksize>`.
Only the filtering is timed (not file IO). For MPI, *total* = scatter + halo exchange + compute + gather,
*compute* = the slowest rank's filtering time. For seq/OpenMP, total = compute.

MPI refuses to run if a process would get fewer than `max(1, ksize/2)` image rows (each rank needs at least
as many rows as the halo its neighbour asks for). Use fewer processes, or the seq/OpenMP version, in that case.

## Full pipeline

```bash
python scripts/make_inputs.py      # generates the test images (add --max 4096 to skip 8192x8192)
bash   scripts/build.sh
python scripts/verify.py           # seq vs OMP vs MPI byte-identical + scipy reference, kernels 1-15 -> results/verify.md
bash   scripts/benchmark.sh        # 5 runs per config, 3x3 on all images + 5/7/9/15 on 3 images -> results/results.csv
python scripts/plot.py             # medians, tables.md, charts, fixed_vs_dynamic.md
```
`benchmark.sh` respects `REPS`, `COUNTS`, `IMAGES`, `KSIZES_EXTRA` and `IMAGES_EXTRA` environment variables,
e.g. `REPS=3 COUNTS="1 2 4" IMAGES="lena.png" KSIZES_EXTRA="5" IMAGES_EXTRA="lena.png" bash scripts/benchmark.sh`.

`results/fixed3x3_baseline/` keeps the results of the earlier fixed-3x3 build (kernel size as a compile-time
constant), used to measure what making the kernel size dynamic costs at 3x3.
