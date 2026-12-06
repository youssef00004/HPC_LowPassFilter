# Parallel Low Pass Filter (Blurring): Final Project Report

**Course:** High Performance Computing, Project #1

**Team members / IDs:** *to be completed by the team*

**Report date:** 2026-12-06

---

## 0. How to read this report (evidence labels)

Every claim in this report carries one of these labels:

| Label | Meaning |
|---|---|
| **[Audit run]** | Executed during the final audit (2026-12-06) on a scratch copy of `submission/`, built from its unmodified sources |
| **[Recorded]** | Executed earlier in the project. The output is stored in a file that was inspected: `results/verify.md`, `results/verify_details.csv` or `submission/results/*.csv` |
| **[Inspected]** | Established by reading source code, Git history or file contents, without running anything |
| **[Not tested]** | Not executed by anyone. Stated as a limitation |

Paths are relative to the `submission/` folder unless stated otherwise. The "development project" is the full working folder (`HPC_LowPassFilter/`) from which `submission/` was copied.

---

## 1. Project Overview

The project implements a **low pass (box/mean) filter** for images, in three versions that share one convolution routine:

| Program | Parallelism | Command line |
|---|---|---|
| `lpf_seq` | none (baseline) | `lpf_seq <input> <output> [ksize]` |
| `lpf_omp` | OpenMP threads; image rows split statically | `lpf_omp <input> <output> <threads> [ksize]` |
| `lpf_mpi` | MPI processes; rows scattered, halo rows exchanged, results gathered | `mpiexec -n <P> lpf_mpi <input> <output> [ksize]` |

- The kernel is 3×3 by default, with every weight 1/9.
- Any odd kernel size from 1 to 255 can be chosen at run time (the bonus).
- Image borders use **border replication**.
- The thread count, process count, input file, output file and kernel size are all given on the command line.
- Images are read and written with the public-domain `stb_image` / `stb_image_write` headers (`include/`).

**Final verdict, in short:**
- All mandatory functional requirements and the bonus are met, with strong evidence.
- Two items remain for the team: confirming the course's authorization for AI-assisted code (sections 14 and 16), and adding a real terminal screenshot (section 13).

---

## 2. Original Assignment Requirements

**Source.** The original assignment text was located and re-read for this audit:
- the "Project #1: Parallel Low Pass Filter (Blurring)" description page (an image provided by the team);
- the "General Notes / Deliverables" text;
- the team's note that the dataset for this project is only `lena.png`.

No requirement below comes from earlier audit reports.

### 2.1 Explicitly required

| ID | Category | Requirement (from the assignment) |
|---|---|---|
| F1 | Functional | Low pass filtering by convolution: each output pixel is computed by aligning a fixed-size kernel on the image and summing the element-wise products |
| F2 | Functional | The low pass kernel is the 3×3 kernel with all weights 1/9 |
| F3 | Functional | Border pixels: "either by zero padding or border replication. You can handle the case by any method of these." |
| S1 | Sequential | "Sequential (Compulsory)" |
| O1 | OpenMP | "openMP (Compulsory)" |
| M1 | MPI | "MPI (Compulsory)" |
| P1 | Parallel | "Your code must handle the problem in parallel as this will be the primary thing to be evaluated." |
| C1 | Runtime config. | "The Number of Nodes 'Processes' / threads should be dynamic" |
| C2 | Runtime config. | "the input size is also dynamic" |
| T1 | Testing | "Test your work on a large variety of inputs with different number of nodes" |
| IO1 | Input/output | Dataset from the drive link, which for this project is only `lena.png`; any other images may also be used |
| IO2 | Input/output | Image reading/writing: a template was provided, "you are free to use any other library" |
| B1 | Bonus | "make it work on a dynamic kernel filter size instead of fixed 3x3" |
| D1 | Deliverable | Project source code |
| D2a | Deliverable | Report: "your implementation with a proper description" |
| D2b | Deliverable | Report: "Screenshot of the input and output" |
| D2c | Deliverable | Report: "Comparison between each approach with respect to the time taken by each one, and your conclusion" |
| A1 | Academic | No copying of project code from other teams |
| A2 | Academic | No "AI-generated code without authorization" |
| A3 | Academic | Teams with more than 5 members need prior approval for additional work |

### 2.2 Implied by the assignment

| ID | Implied requirement | Why it is implied |
|---|---|---|
| I1 | The output is a smoothed image of the same size as the input | The "Input and Output" example shows an image and its blurred version |
| I2 | Colour images are handled | The assignment's example image is a colour photograph |
| I3 | The three versions compute the same filter | A time comparison between approaches (D2c) is only meaningful if they solve the same problem |

### 2.3 Not requested by the assignment

The following are **not** requirements. Where the project has them, they are optional improvements (section 15):
- a specific rounding rule;
- a maximum kernel size;
- strict argument validation;
- several output formats;
- automated verification scripts;
- benchmark charts;
- a multi-machine cluster;
- a particular compiler or operating system.

---

## 3. System Design and Architecture

```
submission/
├── src/common.h       shared: argument parsing, kernel, filterRow(), image load/save
├── src/lpf_seq.cpp    sequential driver
├── src/lpf_omp.cpp    OpenMP driver
├── src/lpf_mpi.cpp    MPI driver
├── include/           stb_image.h, stb_image_write.h (image IO only)
├── data/input/        lena.png (given) + generated test images
├── data/output/       sample outputs (one per input/kernel) + 4x zoom sheet
├── scripts/           build.sh, build.bat, make_inputs.py, benchmark.sh, plot.py
├── results/           results.csv, results_median.csv, tables.md, chart1-6.png
└── report/            this report
```

**Key design decision.** All three programs call the same function, `filterRow()` in `src/common.h`. It computes one output row from `ksize` input-row pointers. The versions differ only in **which rows each worker computes** and **how the input rows reach that worker**:
- **Sequential:** one loop over all rows.
- **OpenMP:** the same loop, split among threads that share memory.
- **MPI:** each process receives a contiguous block of rows plus the halo rows it needs from its neighbours.

So any difference in output between the versions could only come from wrong row distribution or halo handling. That is exactly what the tests check (section 10).

**Data layout.** An image is a contiguous array of `h` rows of `w × c` bytes, where `c` is the channel count (1 to 4). Every channel is filtered independently.

---

## 4. Low Pass Filter: Mathematical Explanation

Take an input image I with c channels and an odd kernel size k, with radius R = k / 2 (integer division) and n = k². The box filter is:

```
                      1     R     R
O(y, x, ch) = round(  -  *  Σ     Σ   I( clamp(y+dy, 0, h-1), clamp(x+dx, 0, w-1), ch ) )
                      n   dy=-R dx=-R
```

Here `clamp` limits a coordinate to the image. For k = 3 this is exactly the assignment's kernel: nine weights of 1/9 (requirement F2).

**Implementation** (`src/common.h`, `filterRow`, lines 95–112) **[Inspected]**:
- The kernel is stored as integer weights, all 1 (`makeKernel`, line 79). The factor 1/n is applied once per output value, so the kernel is still K = (1/k²) · ones(k, k).
- The window sum is accumulated in an `int`. The largest possible sum is 255 · 255² + 255²/2 ≈ 1.66 × 10⁷, far below `INT_MAX`; a `static_assert` checks this at compile time (line 35).
- Rounding: `(sum + n/2) / n`, integer division. Because n = k² is odd, the exact mean can never end in .5. This expression is therefore exactly the nearest integer, and the result is never above 255.
- **Border replication** (F3):
  - columns are clamped inside `filterRow` (`clampi`, line 105);
  - rows are clamped by the caller (sequential/OpenMP), or replicated into the halo by the first and last MPI rank.
- **Worked check** **[Recorded]**: on a 3×3 test image with values 10, 20, …, 90, the expected border-replicated output `[[23,30,37],[43,50,57],[63,70,77]]` was computed by hand. The test reference reproduced it exactly (`results/verify.md`, "Reference self-check").

**Integer accumulation, original vs. final.** The original version stored the weights as `float` (1/k²), summed in `float` and rounded with `+0.5f`. The final version uses the exact integer form above. The audit compared both builds against an exact integer reference **[Audit run]**:

| Kernel | `lena.png` | `lena_noisy.png` | `odd_1001x777.png` | `lena_gray.png` | `lena_rgb.png` |
|---|---|---|---|---|---|
| 3, 5, 7, 9, 11, 15, 19, 21 | 0 | 0 | 0 | 0 | 0 |
| 23 | 0 | 0 | 7 | 0 | 0 |
| 25 | 0 | 0 | 25 | 0 | 0 |
| 31 | 0 | 0 | 22 | 0 | 0 |
| 41 | 231 | 72 | 1020 | 77 | 184 |
| 63 | 387 | 137 | 2132 | 129 | 269 |

*Number of output values where the **original** float build differs from the exact result, always by 1. The final build differs in 0 values in every cell.*

**Conclusion:**
- For the **required 3×3 filter**, and every kernel up to 21×21, the original float version already gave exact results on these inputs.
- The integer change is a correctness fix for **large bonus kernels** (≥ 23), where float rounding error flipped some values by 1.
- It does not change the mathematical filter.

---

## 5. Sequential Implementation (`src/lpf_seq.cpp`)

**[Inspected]**
1. **Arguments.**
   - `<input> <output> [ksize]` are parsed strictly (`parseKsize`): an odd integer from 1 to 255, default 3. Values like `3abc`, `5.9` or `4` are rejected.
   - The output extension must be `.png`, `.jpg`/`.jpeg` or `.bmp`, checked before any work is done.
2. **Input.** The image is loaded with its own channel count (`stbi_load(..., 0)`). The output buffer allocation is checked.
3. **Filtering** (lines 31–35). For each row `y`, a table of `ksize` row pointers is built with clamped row indices (vertical border replication), then `filterRow` computes the row.
4. **Timing.** Only the filtering loop is timed (`std::chrono::steady_clock`). File IO is excluded.
5. **Output.** The image is saved in the format given by the extension. A human-readable line and a machine-readable `RESULT` line are printed.

**Assessment:** correct and complete for S1, F1–F3 and B1. Resources are freed on every path.

---

## 6. OpenMP Implementation (`src/lpf_omp.cpp`)

**[Inspected]**

```cpp
omp_set_num_threads(threads);                       // threads from the command line (1..1024)
#pragma omp parallel
{
    std::vector<const unsigned char*> rows(ksize);  // declared inside the region -> private per thread
    #pragma omp for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int ky = 0; ky < ksize; ++ky)
            rows[ky] = in + (size_t)clampi(y + ky - R, 0, h - 1) * rowBytes;
        filterRow(rows.data(), out + (size_t)y * rowBytes, w, c, k.data(), ksize);
    }
}
```

**Work distribution.**
- The rows are divided into equal contiguous blocks, one per thread (`schedule(static)`).
- Every row costs the same (`w · c · k²` multiply-adds), so a static schedule is the appropriate choice. Lab 3 notes that static scheduling has no run-time coordination cost.

**Race conditions.** There are none:
- `in` and `k` are only read;
- each loop iteration writes a different output row (`out + y·rowBytes`);
- the row-pointer table is declared inside the parallel region, so each thread has its own copy;
- the loop variable `y` is private by rule.

No `critical`, `atomic` or `reduction` is needed, because no shared variable is updated. The implicit barrier at the end of the `for` and the join at the end of the region guarantee the output is complete before it is saved.

**Same output as sequential.** Every iteration executes exactly the sequential loop body, so the output cannot depend on the thread count. Confirmed by testing (section 10).

**Timing.** `std::chrono::steady_clock` is used instead of the lab's `omp_get_wtime()`. The reason, stated in the source comment, was checked in this audit: with the MinGW libgomp used here, `omp_get_wtick()` returns **0.001 s** **[Audit run]**. That resolution is too coarse for runs of about 5 ms.

---

## 7. MPI Implementation (`src/lpf_mpi.cpp`)

**[Inspected]** Steps, in order:

1. **Setup.**
   - `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`.
   - Rank 0 parses the kernel size, checks the output format, loads the image and allocates the full result buffer.
   - On any failure, rank 0 broadcasts `w = 0`, and **all ranks finalize together** (no deadlock).
2. **`MPI_Bcast`** of `{w, h, c, ksize}` to all ranks.
3. **Feasibility check.** With P > 1, each rank must own at least `max(1, R)` rows, so that the R halo rows it sends to a neighbour exist. Otherwise every rank prints the reason (rank 0) and exits. With P = 1 there is no exchange, so any image works.
4. **Row distribution.**
   - `rows_i = h/P + (i < h mod P ? 1 : 0)`; byte counts `counts[i] = rows_i · w · c` and displacements are prefix sums.
   - So the first `h mod P` ranks get one extra row. Every row is assigned exactly once, and the blocks are contiguous and in order.
   - **`MPI_Scatterv`** sends each block into the middle of a local buffer laid out as `[R halo rows | own rows | R halo rows]`.
5. **Halo exchange** (only when P > 1), with two **`MPI_Sendrecv`** calls:
   - each rank sends its first R rows **up** and receives its bottom halo from **below** (tag 0);
   - then it sends its last R rows **down** and receives its top halo from **above** (tag 1).
   - The first and last ranks use `MPI_PROC_NULL` as the missing neighbour, which turns that half of the call into a no-op.
   - Because the sends and receives are paired inside `Sendrecv`, the exchange cannot deadlock (the problem Lab 6 describes).
6. **Image-border replication.** Rank 0 fills its top halo with copies of image row 0. The last rank fills its bottom halo with copies of the last image row. This is identical to the global row clamping of the sequential version.
7. **Compute.** Each rank runs the sequential loop on its own rows; local row `y + ky` of the buffer is global row `y − R + ky`.
8. **`MPI_Gatherv`** collects the blocks into rank 0's result buffer, using the same counts and displacements.
9. **Timing.**
   - `MPI_Barrier`, then `MPI_Wtime` before the scatter.
   - *Total* = scatter + halo + compute + gather.
   - *Compute* = filtering time per rank; `MPI_Reduce(MPI_MAX)` reports the slowest rank.
10. **Output.** Rank 0 saves the image; all ranks finalize.

**Correctness argument.**
- A middle rank needs exactly R rows above and R below its block.
- Because every rank owns at least R rows (step 3), these rows all lie in the immediate neighbours. The `Sendrecv` pairs deliver exactly those rows.
- At the image edges, replication gives the same values as clamping.
- So every rank applies `filterRow` to the same input rows as the sequential program.

**Integer limits.** MPI counts are `int` byte counts. `stb_image` refuses images whose `w·h·c` exceeds `INT_MAX` (`stbi__mad3sizes_valid`, `include/stb_image.h` line 1092) **[Inspected]**, so these counts cannot overflow.

**Limitation (documented in the README).** With P > 1, `h / P ≥ max(1, k/2)` is required. Two examples:
- 8 processes with a 255×255 kernel on the 512-row Lena would leave 64 rows per rank, fewer than the 127 needed. This case is refused **[Audit run]**.
- 3×3 on `lena.png` works with up to 512 processes.

The program refuses with a clear message. It does not compute a wrong result.

---

## 8. Border Handling and Halo Exchange: Summary

| Border | Sequential / OpenMP | MPI |
|---|---|---|
| Left/right columns | clamped in `filterRow` | clamped in `filterRow` (each rank holds full rows) |
| Top/bottom image rows | row index clamped when building the row-pointer table | rank 0 / rank P−1 copy the first/last row into their halo |
| Internal block boundaries | not applicable (shared memory) | R halo rows from each neighbour via `MPI_Sendrecv` |

These cases are all covered by the recorded tests:
- the 1-row and 1-column synthetic images;
- kernels much larger than the image (101, 255);
- block boundaries for 2 to 16 processes, with even and uneven row splits.

---

## 9. Comparison with the Seven Course Labs

The labs were read in full. Most of their code examples are images, so every page was also run through OCR. A function is listed as "taught" only if it appears in a lab.

| Lab | What it teaches | Where the project uses it | Difference from the lab, and why |
|---|---|---|---|
| **Lab 1** (OpenMP basics) | Fork-join model; `#pragma omp parallel private(tid)`; `omp_get_thread_num`, `omp_get_num_threads`, `omp_set_num_threads`; Visual Studio set-up | `omp_set_num_threads(threads)` with the count from the command line; a `#pragma omp parallel` region | Work is divided with a work-sharing `for` (Labs 2–3), not by hand from `omp_get_thread_num`. Built with `g++ -fopenmp` instead of Visual Studio: an environment difference, not a technique difference |
| **Lab 2** (directives and clauses) | `parallel`, `for`, `parallel for`, `sections`; `private`, `firstprivate`, `lastprivate`, `shared`, `default`, `reduction` | A separate `parallel` + `for`, exactly as Lab 2 shows | Privacy comes from declaring the row-pointer vector **inside** the region rather than a `private(...)` clause. This is equivalent, and the correct choice here: `private(v)` on a `std::vector` gives each thread an empty vector. No `reduction`, because there is nothing to accumulate |
| **Lab 3** (scheduling, `nowait`, `collapse`) | `schedule(static/dynamic/guided)`, `nowait`, `collapse(n)`, `master`, `barrier` | `schedule(static)`, the lab's recommendation for iterations of equal cost | `collapse` is not used. It helps "when the outer loop has too few iterations", but here there are ≥ 512 rows for at most 32 threads. `nowait` is not needed |
| **Lab 4** (work-sharing, synchronization) | `for` / `sections` / `single`; `critical`, `atomic`, `barrier`; timing with `omp_get_wtime()` | No synchronization directives are needed: writes go to disjoint rows (section 6) | **Timing differs**: `std::chrono::steady_clock` instead of `omp_get_wtime()`. Justified by the measured 1 ms tick (section 6). The same clock is used for the sequential version, so the comparison is fair. Not taught in the labs |
| **Lab 5** (MPI introduction) | `MPI_Init`, `MPI_Finalize`, `MPI_Comm_size`, `MPI_Comm_rank`, blocking `MPI_Send` / `MPI_Recv`, `MPI_STATUS_IGNORE` | `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Finalize`, `MPI_STATUS_IGNORE` | No direct `Send`/`Recv`: the point-to-point exchange uses `Sendrecv` (Lab 6), and distribution uses collectives (Lab 7) |
| **Lab 6** (point-to-point, deadlocks) | Blocking/non-blocking (`Isend`, `Irecv`, `Wait`); deadlock cases; **`MPI_Sendrecv`**, whose example even exchanges a `halobuf` with `myrank+1` / `myrank-1` | Halo exchange with two `MPI_Sendrecv` calls between rank±1 | `MPI_PROC_NULL` (**not in the labs**) makes the edge ranks' calls no-ops, instead of `if (rank == 0)` branches. It is the standard MPI idiom and keeps the exchange deadlock-free |
| **Lab 7** (collectives) | `MPI_Bcast`, `MPI_Scatter`, `MPI_Gather` | `MPI_Bcast` of the image dimensions | **`MPI_Scatterv` / `MPI_Gatherv`** (**not in the labs**) instead of `Scatter` / `Gather`, because the row count is generally not divisible by P (e.g. 777 rows over 5 processes, tested). Lab-only alternatives would be padding the image or sending the remainder by hand |

**Not taught in any lab** (verified by searching the text and OCR of all seven labs):
- `MPI_Scatterv`, `MPI_Gatherv`, `MPI_PROC_NULL`;
- `MPI_Barrier`, `MPI_Wtime`, `MPI_Reduce` (with `MPI_MAX`);
- the `MPI_UNSIGNED_CHAR` datatype (the labs use `MPI_INT` and `MPI_DOUBLE`);
- `std::chrono`;
- the `stb_image` library (the assignment allows any image library).

Each one has a direct purpose, explained above. The team should be ready to explain these in a discussion. None of them is an incorrect use of its API.

---

## 10. Testing and Correctness Verification

### 10.1 Tests executed during this audit [Audit run]

The audit used a scratch copy of `submission/`; the submission itself was not modified.
- **Toolchain:** MinGW-w64 g++ 13.1, `-O2 -std=c++17 -Wall -Wextra -static`. The MPI build used the MS-MPI 8.0 runtime and Microsoft's `mpi.h`.
- **Build:** all three programs compiled with **no warnings**.

Outputs were compared with an **independent exact reference** written for the audit in Python/NumPy: edge padding plus a summed-area table in 64-bit integers, with no code shared with `filterRow`.

| Inputs × kernel | Runs per case | Result |
|---|---|---|
| `lena.png` (512², RGBA) × 3, 7, 15; `lena_noisy.png` (512², gray) × 3, 7; `odd_1001x777.png` (RGB) × 3, 7; `lena_1024.png` × 3; `lena_2048.png` × 5 | seq; OpenMP 1, 3, 8, 16 threads; MPI 1, 2, 3, 4, 5, 7, 8 processes (12 runs) | **108 / 108 runs: 0 differing values** |
| The 6 sample outputs in `data/output/` | regenerated with `lpf_seq` | **6 / 6 pixel-identical** |
| MPI, 8 processes, 255×255 on 512 rows | expected refusal | **refused**, exit 1, clear message |
| Even kernel `4`; threads `3abc`; output `.tga`; missing input | expected rejection | **all rejected**, exit 1 |
| Generated inputs: original `make_inputs.py` run in a scratch folder | compared with `submission/data/input` | **all 6 generated images pixel-identical** |

The MPI process counts 3, 5 and 7 give **uneven row splits** (e.g. 512 = 103+103+102+102+102; 777 = 156+156+155+155+155), and the odd-sized image is uneven for every P > 1.

### 10.2 Previously recorded tests [Recorded]

These are in the development project, not in `submission/`:
- `results/verify.md`
- `results/verify_details.csv`
- `scripts/verify.py`

They were inspected, not re-run, in this audit.

- **1909 of 1909 checks passed, 0 failures.** Breakdown:
  - 1611 filter runs: 141 sequential, 987 OpenMP, 705 MPI. 483 of the MPI runs were filtering runs and 222 were correct refusals of infeasible process counts;
  - 31 self-checks of the reference against brute force and the hand-computed example;
  - 45 command-line tests.
- **Inputs:** all images in `data/input`, including `lena_4096` and `lena_8192`. Plus synthetic edge cases: 1×1, 50×1, 1×50, a gray+alpha 47×33 image, RGBA 301×257, a 0/255 binary 200×200, and the 7×5 random image.
- **Kernels:** 1, 3, 5, 7, 9, 15, 23, 31, 41, 63, 101, 255.
- **Workers:** OpenMP 1, 2, 3, 4, 8, 16, 32 threads; MPI 1, 2, 4, 8, 16 processes.
- **Pass criterion:** exactly **0** differing values against the exact reference. A refusal case passed only if the program actually refused.
- **Build used:** the executables were built at 09:54 on 2026-12-06, after the last source edit at 09:53. So the recorded tests used the final code.

### 10.3 Not tested [Not tested]

- MPI across several physical machines (all MPI runs used one machine through shared memory).
- Linux with OpenMPI or MPICH, and the MSVC compiler.
- `scripts/build.bat`, and the MPI step of `scripts/build.sh`: they need MSYS2, which the audit machine does not have. Both scripts are unchanged from the original repository.
- The out-of-memory path on MPI rank 0 (reviewed in code only). The sequential and OpenMP out-of-memory paths were tested earlier under a memory limit.

---

## 11. Performance Evaluation

### 11.1 Benchmark set-up [Recorded]

| Item | Value |
|---|---|
| Machine | Intel Core i5-1240P laptop: 4 performance + 8 efficiency cores = 12 cores / 16 hardware threads; on AC power |
| OS / compiler | Windows 11; MinGW-w64 g++ 13.1, `-O2 -std=c++17 -static` |
| MPI | MS-MPI 8.0, `mpiexec` on one machine (shared-memory transport) |
| Runs | 1170: 18 image/kernel configurations × (1 seq + 6 OpenMP + 6 MPI worker counts) × 5 repetitions. Worker counts 1, 2, 4, 8, 16, 32 |
| Statistic | Median of 5 runs. Speedup = median sequential time / median parallel time |
| Timed region | Filtering only, no file IO. MPI *total* = scatter + halo + compute + gather; MPI *compute* = slowest rank's filtering |
| Source files | `results/results.csv` (every run), `results/results_median.csv`, `results/tables.md`, `results/chart1-6.png` |

All numbers below come from this single benchmark of the final code. No numbers from other machines or code versions are used. The original repository's results came from an i7-13620H machine with the earlier float build. They are kept, unchanged, only in the development project's `results/archive_float32_i7-13620H/`.

### 11.2 3×3 kernel: time and speedup by image size

| Image (w×h×channels) | Sequential | Best OpenMP | Best MPI (total) | OpenMP at 8 threads | MPI at 8 processes |
|---|---|---|---|---|---|
| `lena.png` 512×512×4 | 20.5 ms | 5.06 ms, **4.04×** (4 threads) | 5.94 ms, **3.44×** (4) | 3.81× | 2.94× |
| `odd_1001x777` ×3 | 45.4 ms | 8.86 ms, **5.12×** (16) | 10.78 ms, **4.21×** (8) | 4.58× | 4.21× |
| `lena_1024` ×3 | 63.6 ms | 10.16 ms, **6.26×** (16) | 13.89 ms, **4.58×** (4) | 5.07× | 4.41× |
| `lena_2048` ×3 | 221.5 ms | 38.6 ms, **5.73×** (32) | 52.5 ms, **4.22×** (16) | 4.53× | 4.05× |
| `lena_4096` ×3 | 731.9 ms | 111.2 ms, **6.58×** (32) | 186.5 ms, **3.92×** (16) | 3.81× | 3.35× |
| `lena_8192` ×3 | 2448 ms | 515.5 ms, **4.75×** (16) | 724.4 ms, **3.38×** (16) | 2.81× | 2.69× |

![Speedup by image size, 3x3 kernel](../results/chart4_speedup_by_size.png)
*Figure 1: Speedup against the sequential version for each image (3×3 kernel). Left: OpenMP. Right: MPI total time. Shaded: above 12 physical cores (SMT) and above 16 hardware threads (oversubscribed).*

![Time vs workers](../results/chart1_time_vs_workers.png)
*Figure 2: Filtering time against the number of threads/processes (from `results/chart1_time_vs_workers.png`).*

![Speedup on lena_8192](../results/chart2_speedup.png)
*Figure 3: Speedup on the largest image, `lena_8192.png` (8192×8192, 3×3), showing OpenMP, MPI total and MPI compute-only.*

![Time vs image size](../results/chart3_time_vs_size.png)
*Figure 4: Time against image size, 3×3 kernel.*

### 11.3 Effect of kernel size (bonus)

| Image, kernel | Sequential | Best OpenMP | Best MPI (total) |
|---|---|---|---|
| `lena.png`, 3 / 5 / 7 / 9 / 15 | 20.5 / 48.9 / 90.7 / 160.7 / 241.3 ms | 4.04× / 5.53× / 5.82× / **6.54×** / 6.39× | 3.44× / 4.31× / 4.97× / **5.06×** / 4.33× |
| `lena_2048`, 3 / 5 / 7 / 9 / 15 | 0.22 / 0.32 / 0.61 / 1.06 / 3.00 s | 5.73× / 5.98× / 6.07× / 6.41× / 5.78× | 4.22× / 3.61× / 3.89× / 4.45× / 4.63× |
| `lena_4096`, 3 / 5 / 7 / 9 / 15 | 0.73 / 1.83 / 2.78 / 4.50 / 19.8 s | 6.58× / 5.82× / 4.13× / 3.79× / 4.69× | 3.92× / 3.55× / 3.41× / 3.18× / 3.82× |

![Speedup by kernel size](../results/chart5_speedup_by_ksize.png)
*Figure 5: Speedup by kernel size.*

![Time vs kernel size](../results/chart6_time_vs_ksize.png)
*Figure 6: Time against kernel size.*

### 11.4 Analysis

- **Sequential.**
  - Cost grows with pixels × channels × k². This is the direct box filter, so there is no sliding-sum optimization.
  - Measured cost: about 1.0 to 2.2 ns per pixel·channel·kernel tap. The per-tap cost falls as k grows, because the per-pixel overhead is spread over more taps.
- **OpenMP.**
  - Fastest on this machine in every configuration measured. It has no data movement: threads read the shared input directly.
  - At 3×3 it reaches 1.7 to 2.5× at 2 threads and 2.7 to 5.1× at 4 threads. It is closest to linear on the medium images and furthest on `lena_8192`.
  - From 4 to 8 threads it often flattens (e.g. `lena_8192`: 2.74× → 2.81×). A likely cause, not proven here: the static schedule gives equal rows to the fast P-cores and the slower E-cores, so the P-cores wait.
  - Large images gain again at 16 threads (SMT), up to 6.6×.
- **MPI.**
  - Speedups of 3.4 to 5.1× (total time). Below OpenMP here, because the whole image is copied rank 0 → workers → rank 0 (Scatterv/Gatherv), on top of a small halo exchange.
  - **Communication overhead** = 1 − compute/total. With ≤ 8 processes on images of 2048² or more it is 5–13%. On the small `lena.png` it rises to 49% at 8 processes and 72% at 16, where the 5 ms of work no longer covers the fixed costs.
- **Effect of thread/process count.**
  - Beyond 16 workers the machine is oversubscribed.
  - OpenMP stays flat. MPI total time gets worse (e.g. `lena.png`: 0.97× at 32 processes).
  - MPI compute-only speedups above 16 processes (up to 13.7×) **overstate** the real gain. Ranks are time-sliced, so their compute windows do not overlap, and the chart says so.
- **Effect of image size.**
  - Small images peak early (`lena.png`: best at 4 threads/processes), because thread start-up and communication dominate.
  - Medium and large images keep improving up to 16–32 workers.
  - The 8192² image (about 200 MB in and 200 MB out) scales less (4.75×). This is consistent with memory bandwidth becoming the limit (a hypothesis; memory traffic was not measured).
- **Effect of kernel size.**
  - A larger kernel means more arithmetic per byte moved, so parallel efficiency improves for small and medium images (`lena.png`: OpenMP 4.0× at 3×3 → 6.5× at 9×9; MPI 3.4× → 5.1×).
  - On `lena_4096` the trend is irregular. Those runs last seconds to minutes and are affected by throttling (next point).
- **Hardware limitations and throttling.** The laptop throttles under long sustained load.
  - Example: the 5 sequential runs of `lena_4096` at 15×15 took 11.9, 20.6, 19.8, 19.9 and 18.7 s.
  - Across all configurations, the median ratio of slowest to fastest run is 1.26, and the worst is 3.6.
  - Medians reduce this effect but do not remove it. Compare trends, not single values.
- **Baseline caveat.**
  - At 3×3, OpenMP with 1 thread and MPI with 1 process are up to 18% *faster* than the sequential program in the medians (e.g. `lena_1024`: 56.4 and 53.8 ms vs 63.6 ms). The one exception is MPI on `lena_8192`, which is 3% slower. The cause was not investigated.
  - Speedups against the sequential program are therefore slightly optimistic.
  - Self-relative speedups (1 worker vs. best) are a little lower: `lena_8192`: OpenMP 4.40×, MPI 3.50×; `lena_4096`: OpenMP 5.80×, MPI 3.40×.
- **OpenMP vs MPI.** OpenMP was faster than MPI (total time) in these single-machine measurements. This is **not** a general result:
  - MPI's advantage is running across several machines with separate memory, which was not tested;
  - MPI's compute phase alone scales about as well as OpenMP's.

### 11.5 Conclusion of the time comparison (deliverable D2c)

- On one 12-core laptop, both parallel versions clearly beat the sequential baseline:
  - **OpenMP:** up to **6.6×** faster;
  - **MPI:** up to **5.1×** faster, including all communication.
- The 3×3 filter is cheap per pixel, so for small images the gain is limited by overheads: about 4× on the 512×512 `lena.png`.
- Larger images and larger kernels give the parallel versions more work per worker, and better speedups.
- On a single shared-memory machine, OpenMP is the simpler and faster choice. MPI pays for copying the image between processes, but it is the version that could use several machines.

---

## 12. Results Tables and Charts

The complete per-configuration tables are in `results/tables.md`: medians, speedup and efficiency for every image, kernel and worker count. The raw data is in:
- `results/results.csv` (1170 runs);
- `results/results_median.csv`.

The six charts are Figures 1–6 above. They were generated by `scripts/plot.py` from the same CSV files.

---

## 13. Input and Output Demonstrations

All images below are files written by the programs, or the input files themselves. They are not modified, apart from scaling for display. For each input and kernel size, the sequential, OpenMP and MPI versions produced **pixel-identical** files (section 10), so one representative file is shown.

| | |
|---|---|
| ![lena.png input](../data/input/lena.png) | ![lena 3x3](../data/output/lena_blur3x3.png) |
| *Input: `lena.png` (512×512, RGBA, the given dataset)* | *Output: 3×3 kernel (required filter), `lena_blur3x3.png`* |
| ![lena 7x7](../data/output/lena_blur7x7.png) | ![lena 15x15](../data/output/lena_blur15x15.png) |
| *Output: 7×7 kernel (bonus), `lena_blur7x7.png`* | *Output: 15×15 kernel (bonus), `lena_blur15x15.png`* |

The blur grows with kernel size. Sharpness, measured as the mean absolute Laplacian, falls from 13.7 (input) to 4.7, 1.9 and 1.2 for 3×3, 7×7 and 15×15 **[Audit run]**.

| | |
|---|---|
| ![noisy input](../data/input/lena_noisy.png) | ![noisy 3x3](../data/output/lena_noisy_blur3x3.png) |
| *Input: `lena_noisy.png` (512×512, gray, 5% salt-and-pepper noise)* | *Output: 3×3 kernel, `lena_noisy_blur3x3.png`* |
| ![noisy 7x7](../data/output/lena_noisy_blur7x7.png) | ![odd 7x7](../data/output/odd_1001x777_blur7x7.png) |
| *Output: 7×7 kernel, `lena_noisy_blur7x7.png`* | *Output: `odd_1001x777.png` (RGB, odd size), 7×7 kernel; identical from OpenMP (8 threads) and MPI (5 processes, uneven rows)* |

![zoom](../data/output/sheet_noisy_zoom_x4.png)
*Figure 7: The same 96×96 region of the noisy input, the 3×3 output and the 7×7 output, each enlarged 4× by pixel repetition (no interpolation). The 3×3 filter spreads each noise pixel into a faint 3×3 square; the 7×7 filter averages the noise away. This is the low pass behaviour the assignment describes.*

**Console output** of the three programs, captured during this audit **[Audit run]**. These are single runs, not benchmark values:

```
$ bin/lpf_seq data/input/lena.png out/lena_seq.png
Sequential: 512x512, 4 channel(s), kernel 3x3, filter time 11.239 ms
RESULT seq 512 512 4 1 11.239 11.239 3
$ bin/lpf_omp data/input/lena.png out/lena_omp.png 8
OpenMP (8 threads): 512x512, 4 channel(s), kernel 3x3, filter time 4.686 ms
RESULT omp 512 512 4 8 4.686 4.686 3
$ mpiexec -n 4 bin/lpf_mpi data/input/lena.png out/lena_mpi.png
MPI (4 processes): 512x512, 4 channel(s), kernel 3x3, total 5.261 ms, compute (max over ranks) 3.628 ms
RESULT mpi 512 512 4 4 5.261 3.628 3
$ mpiexec -n 5 bin/lpf_mpi data/input/odd_1001x777.png out/odd_mpi.png 7
MPI (5 processes): 1001x777, 3 channel(s), kernel 7x7, total 66.661 ms, compute (max over ranks) 64.238 ms
RESULT mpi 1001 777 3 5 66.661 64.238 7
$ bin/lpf_omp data/input/lena.png out/x.png 8 4
Error: kernel size must be odd (got '4')
```

The three `lena.png` outputs above were compared: sequential = OpenMP = MPI, pixel for pixel.

> **Note for the team.** Deliverable D2b asks for *screenshots*. This report contains the actual input/output image files and a text capture of the console. The audit did not take a screen capture. If the instructor expects a real screenshot (as the lab hand-ins do), add one terminal screenshot of a run before submitting.

---

## 14. Original Requirements Compliance Matrix

| ID | Original requirement | Implementation location | Evidence | Status | Notes |
|---|---|---|---|---|---|
| F1 | Convolution low pass filter | `src/common.h` `filterRow` (95–112) | Code review; 108 audit runs + 1611 recorded runs equal the exact reference | **PASS** | |
| F2 | 3×3 kernel, weights 1/9 | `makeKernel` (79) + division by n = 9 | Hand-computed example reproduced; default `ksize` = 3 | **PASS** | Integer weights with one division: the same kernel, applied exactly |
| F3 | Zero padding **or** border replication | `clampi` in `filterRow`; row clamping in seq/OpenMP; halo replication in MPI | 1×1, 1×N, N×1 images and kernels larger than the image all exact | **PASS** | Border replication chosen |
| S1 | Sequential version | `src/lpf_seq.cpp` | Builds without warnings; exact outputs | **PASS** | |
| O1 | OpenMP version | `src/lpf_omp.cpp` | 987 recorded + 36 audit runs, 1–32 threads, all identical to sequential | **PASS** | |
| M1 | MPI version | `src/lpf_mpi.cpp` | 483 recorded filtering runs + 63 audit runs, 1–16 processes, all identical | **PASS** | Single machine only |
| P1 | Problem solved in parallel | OpenMP rows split among threads; MPI rows split among processes | Speedups up to 6.6× (OpenMP) and 5.1× (MPI) | **PASS** | |
| C1 | Threads/processes chosen at run time | `<threads>` argument (1–1024); `mpiexec -n P` | Tested with 1–32 threads and 1–16 processes | **PASS** | MPI needs `h/P ≥ max(1, k/2)`; otherwise a clear refusal (documented) |
| C2 | Input size dynamic | Size read from the file; any w×h, 1–4 channels | Sizes from 1×1 to 8192×8192 tested | **PASS** | |
| T1 | Variety of inputs, different numbers of nodes | `scripts/benchmark.sh`; development `scripts/verify.py` | 18 image/kernel configurations × 13 worker settings benchmarked; 1909 recorded checks | **PASS** | "Nodes" = processes, as the assignment defines; a multi-machine cluster was **not** tested |
| IO1 | Use `lena.png` | `data/input/lena.png`, unchanged since the original commit | Byte-identical to the commit `508877f` version | **PASS** | Other images are derived from it by `make_inputs.py` |
| IO2 | Image library free choice | `include/stb_image*.h` | Allowed by the assignment | **PASS** | |
| I1 | Smoothed output, same size | All programs | Section 13 | **PASS** | |
| I2 | Colour images | Every channel filtered | RGB, RGBA, gray, gray+alpha tested | **PASS** | |
| I3 | Same result from all three versions | Shared `filterRow` | 0 differing values in every comparison | **PASS** | |
| B1 | Bonus: kernel size at run time | `[ksize]` argument, odd 1–255 | Kernels 1–255 tested exactly; timings for 3–15 | **PASS** | Upper limit 255 (documented) |
| D1 | Source code | `src/`, `include/`, `scripts/` | Builds from a clean copy of `submission/` | **PASS** | `build.bat` and `build.sh`'s MPI step not tested (no MSYS2) |
| D2a | Report: implementation description | This report, sections 3–8 | — | **PASS** | Team names still to be added |
| D2b | Report: screenshot of input and output | Section 13 | Real input/output files + console text | **PARTIAL** | No screen capture taken; see the note in section 13 |
| D2c | Report: time comparison + conclusion | Section 11 | `results/*.csv`, charts | **PASS** | One laptop; throttling documented |
| A1 | No copying from other teams | — | The repository was cloned from `github.com/youssef00004/HPC_LowPassFilter` (Git reflog) | **NOT VERIFIED** | The team must confirm this is its own team's repository |
| A2 | No AI-generated code without authorization | — | Post-clone changes to the code, scripts and documentation, and this report, were produced with an AI assistant | **NOT VERIFIED** | **The team must confirm authorization**, or disclose it as required by the course |
| A3 | Team > 5 members needs approval | — | Team size unknown to the audit | **NOT VERIFIED** | |

### 14.1 Answers

1. **Are all mandatory requirements satisfied?**
   - All mandatory **technical** requirements (F1–F3, S1, O1, M1, P1, C1, C2, T1, IO1–IO2, D1, D2a, D2c): yes, with evidence.
   - D2b is partial: a real screenshot still needs to be added.
   - The academic conditions A1–A3 cannot be verified technically; they depend on facts only the team knows.
2. **Are all three implementations present and correct?** Yes. They produce pixel-identical output, equal to an independent exact reference, in every test recorded and every audit run.
3. **Is the bonus satisfied?** Yes: any odd kernel size from 1 to 255, chosen at run time, works in all three versions.
4. **Are there remaining correctness issues?** None found.
   - The MPI process-count restriction is a documented limitation that refuses cleanly; it never produces wrong output.
5. **Are there unnecessary additions that could complicate submission?**
   - The submission is 32 MB, mostly `lena_8192.png` (18 MB) and `lena_4096.png` (7 MB). Both can be regenerated with `scripts/make_inputs.py`. If the upload has a size limit, they are the first candidates to drop. They were kept deliberately for benchmark reproducibility.
   - Optional robustness additions (strict parsing, format checks) add code that the team must be able to explain.
6. **Is the submission folder appropriate?** Yes in structure and content:
   - source, build scripts, the given dataset, generated inputs, non-redundant outputs, results for the final code, and this report;
   - no binaries, logs or archived results from other machines.
7. **Is anything missing?**
   - team names/IDs on the report;
   - a real screenshot (D2b);
   - confirmation of A1/A2;
   - optionally, the verification evidence (`scripts/verify.py`, `results/verify.md`), which exists only in the development project.

---

## 15. Original Clone vs Final Version: Detailed Change History

**Baseline.**
- Commit `508877f` ("Initial commit: HPC low-pass filter (sequential, OpenMP, MPI)"), authored 2026-12-04.
- Cloned on 2026-12-06 at 09:08 from `github.com/youssef00004/HPC_LowPassFilter` (Git reflog).
- The repository has no later commits. Every change below is an uncommitted working-tree change, or a new file.

**Key finding.** The original clone was **already a complete, working project**: three versions, bonus kernel, border replication, verification and benchmark scripts. The audit confirmed that the original build gives exact output for the required 3×3 kernel (section 4). The changes since are:
- a correctness fix for large kernels;
- input/output robustness;
- one MPI edge case;
- stricter tests;
- regenerated results;
- documentation.

**The filter, the border method and both parallelization strategies are unchanged.**

### 15.1 Change table (development project, compared with commit `508877f`)

| File | Original state | Final state | What changed | Why | Classification |
|---|---|---|---|---|---|
| `src/common.h` | `float` weights 1/k², `float` sum, `(int)(sum+0.5f)` | `int` weights, `int` sum, `(sum + n/2)/n`; `static_assert` on overflow | Arithmetic of the same mean | Float rounding gave ±1 errors for k ≥ 23 (section 4) | **Necessary correctness fix** (bonus kernels only; 3×3 unaffected) |
| `src/common.h` | `parseKsize` used `atoi` (`3abc` → 3; no upper bound) | Strict `strtol` parser `parseIntArg`; odd, 1–255 | Argument validation | Garbage arguments were silently accepted; huge kernels were unbounded | Optional robustness improvement |
| `src/common.h` | `saveImage` took the last 4 characters as the extension; **unknown extensions were written as PNG** | `fileExtension()` + `checkOutputFormat()`: `.png/.jpg/.jpeg/.bmp`, checked before filtering | Output format handling | E.g. `out.tga` received PNG data | Bug fix (minor) |
| `src/lpf_seq.cpp` | — | Output-format check; `malloc` failure check; `int` kernel | Error handling | Robustness; follows `common.h` | Optional robustness |
| `src/lpf_omp.cpp` | `threads = atoi(argv[3])`, ≥ 1 | Strict parse 1–1024; format check; `malloc` check; `int` kernel | Validation and error handling | Robustness | Optional robustness (parallel region **unchanged**) |
| `src/lpf_mpi.cpp` | Result buffer allocated after the compute; feasibility check applied also to P = 1 | Rank 0 checks the format and allocates the result **before** `MPI_Bcast`, so all ranks exit together on failure; the check applies only when P > 1; `Sendrecv` skipped when P = 1 | Error paths and the single-process case | The original allocation was unchecked, so a failure would crash rank 0 inside `MPI_Gatherv`; with P = 1, images with fewer rows than k/2 were refused needlessly | Bug fix (edge cases) + robustness (distribution, halo and gather **unchanged**) |
| `scripts/verify.py` | float64 SciPy reference, **±1 tolerance**, kernels ≤ 15 | Exact integer reference (0 tolerance), kernels 1–255, more thread counts, synthetic edge cases, refusal and command-line tests, per-run CSV | Rewritten | The ±1 tolerance hid the float error | Additional tooling / validation (**not in submission**) |
| `scripts/benchmark.sh` | Ignored a failed run if it printed nothing; assumed `data/output` exists | Stops on a non-zero exit code; creates `data/output` | 8 lines | Tooling bugs | Bug fix (tooling) |
| `scripts/plot.py` | CPU fixed to "10 physical / 16 logical" (i7) | `--cpu/--physical/--logical` options, defaulting to the i5 | Labels only | Charts must describe the machine that produced the data | Documentation/tooling |
| `scripts/make_demo.py` | — | New: builds sample outputs and comparison sheets | Added | Input/output demonstrations | Additional tooling (**not in submission**) |
| `README.md` | Original; referenced a `HANDOFF.md` that does not exist | Rewritten: limits, formats, MPI limitation, toolchains, results | Documentation | Accuracy | Documentation improvement |
| `results/*` (CSV, tables, charts, logs, verify) | i7-13620H results of the float build | Regenerated on the i5-1240P with the final build | Replaced | The code changed; results must match the code | Generated artifacts |
| `results/fixed3x3_baseline/`, `results/fixed_vs_dynamic.md` | In `results/` | **Moved** to `results/archive_float32_i7-13620H/` (Git shows them as deleted from their old path) | Moved, content identical (line endings only) | Keep old results separate from new ones | Generated artifacts (preserved) |
| `results/archive_float32_i7-13620H/` | — | Copy of every original `results/` file, content-identical | Added | Preserve the original evidence | Generated artifacts |
| `results/float_vs_int.md`, `results/verify_details.csv` | — | Added | Added | Float vs integer timing; per-run verification | Additional tooling output |
| `data/input/lena_1024…8192.png` | **Not in the repository** (git-ignored, generated) | Generated at 09:56 on 2026-12-06 | Generated | Needed by the benchmark | Generated (pixel-identical to the original `make_inputs.py` output, [Audit run]) |
| `bin/`, `data/output/` | Not in the repository (git-ignored) | Built / generated | Generated | — | Generated artifacts |
| `include/stb_image*.h`, `scripts/build.sh`, `scripts/build.bat`, `scripts/make_inputs.py`, `.gitignore`, all committed input images | — | **Unchanged** | — | — | — |

### 15.2 Did the algorithm change?

| Aspect | Original | Final | Changed? |
|---|---|---|---|
| Mathematical kernel | k×k mean, 1/k² | k×k mean, 1/k² | **No** |
| Arithmetic | `float` multiply-accumulate, round half up | exact integer sum, nearest-integer division | Yes (identical output for k ≤ 21 on all tested inputs; fixes ±1 errors for k ≥ 23) |
| Border handling | Replication (clamping) | Replication (clamping) | **No** |
| OpenMP strategy | `parallel` + `for schedule(static)` over rows | the same | **No** |
| MPI strategy | Bcast → Scatterv → 2× Sendrecv halo → compute → Gatherv → Reduce(MAX) | the same; halo skipped when P = 1 | **No** (edge case only) |

**The final version solves exactly the same assignment problem with the same design.** The differences are confined to arithmetic exactness for large kernels, input/output validation, and error handling.

### 15.3 Added, modified and removed files

**Added** (development project, untracked or git-ignored):
- `results/archive_float32_i7-13620H/` (preserved originals);
- `results/float_vs_int.md`, `results/verify_details.csv`;
- `scripts/make_demo.py`;
- generated `data/input/lena_1024/2048/4096/8192.png`, `bin/`, `data/output/`;
- `submission/`, including this report (`submission/report/Final_Project_Report.md` and `.pdf`).

**Modified:**
- `src/common.h`, `src/lpf_seq.cpp`, `src/lpf_omp.cpp`, `src/lpf_mpi.cpp`;
- `scripts/verify.py`, `scripts/benchmark.sh`, `scripts/plot.py`;
- `README.md`;
- `results/benchmark_log.txt`, `results.csv`, `results_median.csv`, `tables.md`, `verify.md`, `verify_log.txt`, `chart1-6.png` (regenerated).

**Removed from their original path** (moved to the archive, not lost):
- `results/fixed3x3_baseline/` (4 files);
- `results/fixed_vs_dynamic.md`.

**No file of the original repository was deleted.**

**Not copied into `submission/`** (still present in the development project):
- `bin/`;
- `results/archive_float32_i7-13620H/`, `results/verify.md`, `verify_details.csv`, `verify_log.txt`, `benchmark_log.txt`, `float_vs_int.md`;
- `scripts/verify.py`, `scripts/make_demo.py`;
- `data/input/lena_gray.png`, `lena_rgb.png`, `tiny_7x5.png`;
- `data/output/demo/` (seq/OpenMP/MPI copies, which are pixel-identical, and the full-size comparison sheets);
- `.gitignore`.

`submission/README.md` and `submission/data/output/index.md` were written for the submission.

---

## 16. Limitations and Remaining Issues

| # | Issue | Severity | Recommendation |
|---|---|---|---|
| 1 | Academic conditions A1 (origin of the cloned repository) and A2 (AI-assisted changes and report) cannot be verified technically | **Blocking until confirmed by the team** | Confirm authorization with the instructor, or disclose AI use as the course requires |
| 2 | D2b asks for screenshots; the report has image files and console text, not a screen capture | Medium | Add one terminal screenshot of a run |
| 3 | MPI requires `h / P ≥ max(1, k/2)`; it refuses other combinations | Low (documented; never wrong output) | Mention in the oral discussion |
| 4 | All measurements come from one hybrid-core laptop that throttles; MPI was not run on several machines | Low | Present results as trends; a cluster run would strengthen the MPI evaluation |
| 5 | The sequential baseline is usually slower (by up to 18%) than 1-worker parallel runs (cause not investigated); speedups vs. sequential are slightly optimistic | Low | Quote the self-relative speedups alongside (section 11.4) |
| 6 | Several MPI/timing functions and `std::chrono` are not taught in the labs (section 9) | Low (all are justified) | Be ready to explain each |
| 7 | `build.bat` and `build.sh`'s MPI step were not executed in the audit (no MSYS2) | Low (unchanged from the original) | Build once on the team's MSYS2 set-up before submitting |
| 8 | The exhaustive verification tool and its report are not in `submission/` | Low | Optionally add `scripts/verify.py` and `results/verify.md` |
| 9 | The submission is 32 MB, mostly the two largest generated images | Low | Drop them only if the upload limit requires it (they can be regenerated) |

---

## 17. Final Conclusion

- The project implements the assignment's 3×3 low pass filter, with border replication, in sequential, OpenMP and MPI versions.
- It meets the bonus: a run-time kernel size, odd, from 1 to 255.
- Correctness is established beyond code review. In 1611 recorded filtering runs and 108 audit runs, across:
  - inputs from 1×1 to 8192×8192, with 1 to 4 channels;
  - kernels from 1 to 255;
  - 1–32 threads and 1–16 processes, including uneven row splits;

  every output equals an independent exact reference, to the last pixel value.
- On a 12-core laptop:
  - OpenMP reaches up to **6.6×** and MPI up to **5.1×** speedup over the sequential version;
  - the gains are larger for bigger images and kernels, and limited by overheads for the small 512×512 Lena image.

---

## 18. Final Verdict

| Item | Assessment |
|---|---|
| Mandatory requirements | **Satisfied**: F1–F3, S1, O1, M1, P1, C1, C2, T1, IO1–IO2, D1, D2a, D2c. **D2b partial** (add a real screenshot) |
| Bonus | **Satisfied**: dynamic kernel size 1–255 (odd), all three versions, verified exact |
| Optional improvements | Exact integer arithmetic (needed for large kernels); strict argument parsing; output-format validation; out-of-memory handling; MPI single-process edge case; exact verification suite; parameterized charts; reproducible input generation |
| Remaining issues | Academic authorization (A1/A2) to be confirmed by the team; screenshot (D2b); team names on the report. No correctness issues found |
| Differences from the original clone | **Not significant in design.** Same filter, border method and parallel strategies. Changes: integer arithmetic (identical results for k ≤ 21), validation and error handling, one MPI edge case, a stricter test suite, results regenerated on a different machine, documentation |
| Submission readiness | **Technically ready.** Submit after: (1) confirming A1/A2, (2) adding a terminal screenshot, (3) adding the team names |
