# HPC Project: Parallel Low Pass Filter (blur) in C++

Three versions of a k x k averaging (box) blur that share one per-row convolution routine (`src/common.h`).
The kernel is 3x3 by default; any odd size can be given at run time (bonus).

| Program | Parallelism | Command |
|---|---|---|
| `lpf_seq` | none (baseline) | `lpf_seq <input> <output> [ksize]` |
| `lpf_omp` | OpenMP threads, rows split statically | `lpf_omp <input> <output> <threads> [ksize]` |
| `lpf_mpi` | MPI processes: Scatterv + halo exchange (Sendrecv) + Gatherv | `mpiexec -n <P> lpf_mpi <input> <output> [ksize]` |

- Kernel K = (1/ksize²)·ones(ksize, ksize); `ksize` is an odd integer from 1 to 255 (default 3).
  Each output value is round(window sum / ksize²), computed exactly in integer arithmetic.
- Borders: **border replication** (coordinates clamped to the image).
- Any image size; 1-4 channels (gray, gray+alpha, RGB, RGBA); every channel is filtered.
- Threads (OpenMP): 1 to 1024. Processes (MPI): any number, see the limitation below.
- Input: anything `stb_image` reads (png, jpg, bmp, ...). Output: `.png`, `.jpg`/`.jpeg`, `.bmp`
  (chosen by the extension; other extensions are rejected before filtering).
- Invalid arguments (e.g. `3abc`, `5.9`, an even kernel size) stop the program with an error message.
- Only image reading/writing uses an external library: `include/stb_image.h`, `include/stb_image_write.h`
  (public domain, https://github.com/nothings/stb).

**MPI limitation:** with more than one process, every process must get at least `max(1, ksize/2)` image rows
(the halo its neighbour needs); otherwise all ranks stop with an error. With one process any size works.

## Layout

```
src/           lpf_seq.cpp, lpf_omp.cpp, lpf_mpi.cpp, common.h
include/       stb_image.h, stb_image_write.h
data/input/    lena.png (given dataset), lena_noisy.png, odd_1001x777.png,
               lena_1024/2048/4096/8192.png (benchmark images)
data/output/   one sample output per input/kernel size plus a 4x zoom (see data/output/index.md)
scripts/       build.sh, build.bat, make_inputs.py, benchmark.sh, plot.py
results/       results.csv (every run), results_median.csv, tables.md, chart1-6.png
```

The benchmark images are generated from `lena.png` by `scripts/make_inputs.py`:
`lena_noisy.png` = gray Lena with 5% salt-and-pepper noise; `odd_1001x777.png` and `lena_<N>.png` =
bicubic resizes of a 3-channel test image built from Lena (R = Lena, G = Lena mirrored, B = gradient).

## Requirements

- **Windows:** MSYS2 UCRT64 `g++` (`pacman -S mingw-w64-ucrt-x86_64-gcc`), MS-MPI headers/import library
  (`pacman -S mingw-w64-ucrt-x86_64-msmpi`) and the MS-MPI runtime (`msmpisetup.exe`, provides `mpiexec`).
  Any other MinGW-w64 `g++` with the Microsoft MS-MPI SDK (`msmpisdk.msi`) also works.
- **Linux:** `g++` and OpenMPI or MPICH (OpenMPI needs `--oversubscribe` for more processes than cores).
- Scripts only (not needed to build or run the filter): Python 3 with `numpy pillow matplotlib pandas`.

## Build

```bash
bash scripts/build.sh          # MSYS2 UCRT64 shell or Linux (g++ and mpicxx)
```
```bat
scripts\build.bat              :: Windows cmd, C:\msys64\ucrt64\bin on PATH
```
Flags: `-O2 -std=c++17`, plus `-fopenmp` for OpenMP; MPI links `msmpi` (Windows) or uses `mpicxx`.
Binaries go to `bin/`. With another MinGW g++ and the MS-MPI SDK:
```bat
g++ -O2 -std=c++17 -Wall -Iinclude src\lpf_seq.cpp -o bin\lpf_seq.exe
g++ -O2 -std=c++17 -Wall -Iinclude -fopenmp src\lpf_omp.cpp -o bin\lpf_omp.exe
g++ -O2 -std=c++17 -Wall -Iinclude -I"%MSMPI_INC%" src\lpf_mpi.cpp -o bin\lpf_mpi.exe -L"%MSMPI_LIB64%" -lmsmpi
```
When running from cmd/PowerShell, the compiler's `bin` folder must be on `PATH` (for `libgomp-1.dll`,
`libstdc++-6.dll`), or build with `-static`.

## Run

```bash
./bin/lpf_seq data/input/lena.png data/output/lena_seq.png
./bin/lpf_omp data/input/lena.png data/output/lena_omp.png 8
mpiexec -n 4 ./bin/lpf_mpi data/input/lena.png data/output/lena_mpi.png
./bin/lpf_omp data/input/lena.png data/output/lena7_omp.png 8 7          # bonus: 7x7 kernel
mpiexec -n 4 ./bin/lpf_mpi data/input/lena.png data/output/lena7_mpi.png 7
```
Each program prints a summary line and a machine-readable line:
`RESULT <version> <w> <h> <channels> <threads_or_procs> <total_ms> <compute_ms> <ksize>`.
Only the filtering is timed (not file IO). For MPI, *total* = scatter + halo exchange + compute + gather and
*compute* = the slowest rank's filtering time; for seq/OpenMP total = compute.

## Reproduce the benchmark

```bash
python scripts/make_inputs.py   # (re)creates the generated images in data/input/ from lena.png
bash   scripts/benchmark.sh     # 5 runs per configuration -> results/results.csv
python scripts/plot.py --cpu "<CPU name>" --physical <cores> --logical <threads>   # tables.md, charts
```
`benchmark.sh` runs seq, OpenMP and MPI with 1, 2, 4, 8, 16, 32 workers: 3x3 on lena.png, odd_1001x777.png and
lena_1024-8192.png, and kernels 5/7/9/15 on lena.png, lena_2048.png and lena_4096.png. Settings can be changed
with the `REPS`, `COUNTS`, `IMAGES`, `KSIZES_EXTRA`, `IMAGES_EXTRA` environment variables.
`make_inputs.py` also writes the extra test images it creates (gray, RGB and tiny variants); they are not needed here.

## Results in `results/`

Measured with this code on an Intel Core i5-1240P laptop (4 P-cores + 8 E-cores = 12 cores / 16 threads, AC power),
Windows 11, MinGW-w64 g++ 13.1 (`-O2 -std=c++17 -static`), MS-MPI 8.0 on a single machine. Median of 5 runs.

- Best speedups vs sequential: OpenMP 6.6x (lena_4096, 3x3, 32 threads), MPI 5.1x (lena.png, 9x9, 8 processes).
  lena_8192, 3x3: OpenMP 4.75x (16 threads), MPI 3.38x total time (16 processes).
- The laptop throttles under long sustained load, so some configurations vary between runs
  (e.g. lena_4096 15x15 sequential: 11.9 s to 20.6 s); compare trends rather than single values.
- Correctness: for every image and kernel size tested, the three versions produce identical output, equal to an
  exact integer reference of the k x k mean with border replication.
