"""Correctness check.
For every image in data/input/ and every kernel size tested:
  * run seq, OpenMP (1,2,4,8,16 threads) and MPI (1,2,4,8,16 processes),
  * check all outputs are byte-identical (decoded pixels, not file bytes),
  * compare the seq output with an independent exact numpy reference
    (ksize x ksize mean with border replication), no difference allowed.
Kernel sizes: 3 on every image; 1, 5, 7, 15 on every image except the two largest (time);
23 and 31 on images up to 1001x777.
Writes results/verify.md and exits with 1 on any failure.
Usage: python scripts/verify.py   (binaries must be built in bin/)
"""
import glob
import os
import subprocess
import sys
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BIN = os.path.join(ROOT, "bin")
EXE = ".exe" if os.name == "nt" else ""
TMP = os.path.join(ROOT, "data", "output", "verify_tmp")
COUNTS = [1, 2, 4, 8, 16]
KSIZES_ALL = [3]
KSIZES_EXTRA = [1, 5, 7, 15]
SKIP_EXTRA = {"lena_4096.png", "lena_8192.png"}
KSIZES_LARGE = [23, 31]
SKIP_LARGE = SKIP_EXTRA | {"lena_1024.png", "lena_2048.png"}
os.makedirs(TMP, exist_ok=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def pixels(path):
    return np.asarray(Image.open(path))


def reference(img, k):
    """Exact k x k mean in integers (summed-area table), border replication, nearest rounding."""
    a = img.astype(np.int64)
    if a.ndim == 2:
        a = a[:, :, None]
    R, n = k // 2, k * k
    p = np.pad(a, ((R, R), (R, R), (0, 0)), mode="edge")
    s = np.zeros((p.shape[0] + 1, p.shape[1] + 1, p.shape[2]), dtype=np.int64)
    s[1:, 1:] = p.cumsum(axis=0).cumsum(axis=1)
    total = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return ((total + n // 2) // n).astype(np.uint8).reshape(img.shape)


lines = ["| Image | Size | Ch | Kernel | Runs compared | All identical to seq | Max diff vs exact ref | "
         "Values differing from ref | Notes |",
         "|---|---|---|---|---|---|---|---|---|"]
ok_all = True
for path in sorted(glob.glob(os.path.join(ROOT, "data", "input", "*.png"))):
    name = os.path.basename(path)
    src = pixels(path)
    h, w = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    ksizes = sorted(KSIZES_ALL + ([] if name in SKIP_EXTRA else KSIZES_EXTRA)
                    + ([] if name in SKIP_LARGE else KSIZES_LARGE))
    for k in ksizes:
        R = k // 2
        print(f"== {name} ({w}x{h}x{ch}) kernel {k}x{k}", flush=True)
        seq_out = os.path.join(TMP, "seq.png")
        rc, out = run([os.path.join(BIN, "lpf_seq" + EXE), path, seq_out, str(k)])
        assert rc == 0, out
        base = pixels(seq_out)

        runs, identical, notes = 1, True, []
        for t in COUNTS:
            o = os.path.join(TMP, f"omp{t}.png")
            rc, out = run([os.path.join(BIN, "lpf_omp" + EXE), path, o, str(t), str(k)])
            assert rc == 0, out
            same = np.array_equal(pixels(o), base)
            identical &= same
            runs += 1
            print(f"   omp {t:2d}: {'identical' if same else 'DIFFERENT'}", flush=True)
        refused_p = []
        for p in COUNTS:
            o = os.path.join(TMP, f"mpi{p}.png")
            rc, out = run(["mpiexec", "-n", str(p), os.path.join(BIN, "lpf_mpi" + EXE), path, o, str(k)])
            if p > 1 and h // p < max(R, 1):           # expected refusal: a rank would get fewer than R (or 0) rows
                refused = rc != 0 and "Error" in out
                identical &= refused
                refused_p.append(str(p) if refused else f"{p} (NOT refused!)")
                print(f"   mpi {p:2d}: {'refused as expected' if refused else 'NOT REFUSED'}", flush=True)
                continue
            assert rc == 0, out
            same = np.array_equal(pixels(o), base)
            identical &= same
            runs += 1
            print(f"   mpi {p:2d}: {'identical' if same else 'DIFFERENT'}", flush=True)
        if refused_p:
            notes.append(f"MPI -n {', '.join(refused_p)} refused as expected (h={h}, needs >= {max(R, 1)} rows/rank)")

        diff = np.abs(base.astype(np.int16) - reference(src, k).astype(np.int16))
        maxd, ndiff = int(diff.max()), int((diff > 0).sum())
        print(f"   vs exact reference: max diff {maxd}, {ndiff} values differ", flush=True)
        ok = identical and maxd == 0
        ok_all &= ok
        lines.append(f"| {name} | {w}x{h} | {ch} | {k}x{k} | {runs} | {'yes' if identical else 'NO'} | {maxd} | "
                     f"{ndiff} of {diff.size} | {'; '.join(notes)} |")

for f in glob.glob(os.path.join(TMP, "*")):
    os.remove(f)
os.rmdir(TMP)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "verify.md"), "w") as f:
    f.write("\n".join(lines) + "\n\nOVERALL: " + ("PASS" if ok_all else "FAIL") + "\n")
print("\n".join(lines))
print("OVERALL:", "PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)
