# Sample outputs

These are image files written by the programs, not screenshots. The inputs are in `data/input/`.

## Why there is one file per input and kernel size

For every input and kernel size, `lpf_seq`, `lpf_omp` and `lpf_mpi` produce **pixel-identical** output:
0 differing values in the decoded pixels. This holds for all 1909 test runs, which covered OpenMP with 1-32 threads
and MPI with 1-16 processes. Storing three copies of the same pixels would add nothing, so one representative
file is kept, and the table names which programs it equals.

## Filtered outputs

| Output | Input (`data/input/`) | Kernel | Written by | Pixel-identical to | Shows |
|---|---|---|---|---|---|
| `lena_blur3x3.png` | `lena.png` (512x512, RGBA, gray content) | 3x3 | `lpf_seq` | `lpf_omp` 8 threads, `mpiexec -n 4 lpf_mpi` | The required 3x3 filter: mild smoothing |
| `lena_blur7x7.png` | `lena.png` | 7x7 | `lpf_seq` | `lpf_omp` 8 threads, `mpiexec -n 4 lpf_mpi` | Kernel size chosen at run time (bonus): stronger blur |
| `lena_blur15x15.png` | `lena.png` | 15x15 | `lpf_seq` | (sequential only) | Large kernel: heavy blur |
| `lena_noisy_blur3x3.png` | `lena_noisy.png` (512x512, gray, 5% salt-and-pepper noise) | 3x3 | `lpf_seq` | `lpf_omp` 8 threads, `mpiexec -n 4 lpf_mpi` | Low-pass filtering of noise: the noise is attenuated |
| `lena_noisy_blur7x7.png` | `lena_noisy.png` | 7x7 | `lpf_seq` | `lpf_omp` 8 threads, `mpiexec -n 4 lpf_mpi` | The noise is almost fully averaged out, at the cost of detail |
| `odd_1001x777_blur7x7.png` | `odd_1001x777.png` (1001x777, RGB) | 7x7 | `lpf_omp` 8 threads | `mpiexec -n 5 lpf_mpi` | Non-square image with odd sizes and 3 colour channels; 777 rows do not divide evenly among 5 MPI processes |

Sharpness falls as the kernel grows, measured as the mean absolute Laplacian over the colour/gray channels:
- `lena.png`: 13.7 for the input, 4.7 at 3x3, 1.9 at 7x7, 1.2 at 15x15.
- `lena_noisy.png`: 59.7 for the input, 15.2 at 3x3, 4.6 at 7x7.

## Zoomed comparison

| File | Shows |
|---|---|
| `sheet_noisy_zoom_x4.png` | The same 96x96 region (x 200-295, y 220-315) of `lena_noisy.png`, `lena_noisy_blur3x3.png` and `lena_noisy_blur7x7.png`. Each crop is enlarged 4x by pixel repetition (nearest neighbour), so no pixel values are interpolated; only the labels were added. |

At full size, the individual noise pixels are too small to see. In the zoom, they are visible: the 3x3 filter spreads each
noise pixel into a faint 3x3 square, and the 7x7 filter averages them away.

The full-size side-by-side sheets (input next to the 3x3/7x7/15x15 outputs) were left out of the submission. Their
tiles are pixel-identical to `data/input/lena.png`, `data/input/lena_noisy.png` and the outputs above, so they add no
information. Any image viewer, or the report, can place these files next to each other.

## Regenerating an output

```
bin/lpf_seq data/input/lena.png data/output/lena_blur3x3.png 3
bin/lpf_omp data/input/lena.png data/output/lena_blur3x3_omp.png 8 3
mpiexec -n 4 bin/lpf_mpi data/input/lena.png data/output/lena_blur3x3_mpi.png 3
```
All three commands write the same pixels as `lena_blur3x3.png`.
