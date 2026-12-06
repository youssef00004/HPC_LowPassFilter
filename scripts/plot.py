"""Summarise results/results.csv (median of the repeated runs) and draw the charts.
Outputs:
  results/results_median.csv   median per image x version x workers (+ speedup, efficiency)
  results/tables.md            the same as Markdown tables
  results/chart1_time_vs_workers.png, chart2_speedup.png,
  results/chart3_time_vs_size.png,   chart4_speedup_by_size.png        (3x3 kernel)
  results/chart5_speedup_by_ksize.png, chart6_time_vs_ksize.png          (bonus: kernel sizes)
  results/fixed_vs_dynamic.md  only if results/fixed3x3_baseline/ exists (same machine!):
                               3x3 timings, fixed-KSIZE build vs run-time ksize build
Usage: python scripts/plot.py [--cpu NAME --physical N --logical N]
       Give the CPU of the machine that produced results/results.csv (default: the
       machine used for the committed results).
"""
import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
ap = argparse.ArgumentParser()
ap.add_argument("--cpu", default="Intel Core i5-1240P (4 P-cores + 8 E-cores)")
ap.add_argument("--physical", type=int, default=12, help="physical cores of the test machine")
ap.add_argument("--logical", type=int, default=16, help="logical CPUs (hardware threads) of the test machine")
args = ap.parse_args()
PHYS, LOGICAL = args.physical, args.logical  # cores of the test machine

# Palette: validated categorical slots (blue, orange, aqua) + gray for the reference.
C_OMP, C_MPI, C_MPIC, C_SEQ, C_IDEAL = "#257de0", "#f47230", "#00b894", "#666666", "#c2c2c2"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 7, "legend.frameon": False, "axes.titlecolor": INK,
    "axes.titlesize": 11, "figure.dpi": 130,
})

raw = pd.read_csv(os.path.join(RES, "results.csv"))
if "ksize" not in raw:                       # results from the fixed-3x3 version
    raw["ksize"] = 3


def medians(raw):
    med = (raw.groupby(["image", "version", "w", "h", "c", "workers", "ksize"], as_index=False)
              [["total_ms", "compute_ms"]].median())
    seq = med[med.version == "seq"].set_index(["image", "ksize"])["total_ms"]
    med["seq_ms"] = [seq[(i, k)] for i, k in zip(med.image, med.ksize)]
    med["speedup_total"] = med.seq_ms / med.total_ms
    med["speedup_compute"] = med.seq_ms / med.compute_ms
    med["eff_total"] = med.speedup_total / med.workers
    med["eff_compute"] = med.speedup_compute / med.workers
    med["pixels"] = med.w * med.h
    return med.sort_values(["ksize", "pixels", "image", "version", "workers"])


med_all = medians(raw)
med_all.to_csv(os.path.join(RES, "results_median.csv"), index=False, float_format="%.4f")


def note(n):
    return " (> physical cores, uses SMT)" if PHYS < n <= LOGICAL else (" (oversubscribed)" if n > LOGICAL else "")


# ---- Markdown tables ----
md = [f"Median of {raw.run.max()} runs. Speedup = seq time / version time; efficiency = speedup / workers.",
      f"Machine: {args.cpu}, {PHYS} physical / {LOGICAL} logical cores. "
      f"Worker counts above {PHYS} use SMT; above {LOGICAL} the machine is oversubscribed.", ""]
for (k, img), g in med_all.groupby(["ksize", "image"], sort=False):
    r = g.iloc[0]
    md += [f"### {img} ({r.w}x{r.h}, {r.c} ch), kernel {k}x{k} - seq = {r.seq_ms:.3f} ms", "",
           "| Workers | OMP ms | OMP speedup | OMP eff. | MPI total ms | MPI compute ms | MPI speedup (total) | "
           "MPI eff. (total) | MPI speedup (compute) | MPI eff. (compute) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    o = g[g.version == "omp"].set_index("workers")
    m = g[g.version == "mpi"].set_index("workers")
    for n in sorted(o.index):
        md.append(f"| {n}{note(n)} | {o.total_ms[n]:.3f} | {o.speedup_total[n]:.2f} | {o.eff_total[n]:.2f} | "
                  f"{m.total_ms[n]:.3f} | {m.compute_ms[n]:.3f} | {m.speedup_total[n]:.2f} | {m.eff_total[n]:.2f} | "
                  f"{m.speedup_compute[n]:.2f} | {m.eff_compute[n]:.2f} |")
    md.append("")
with open(os.path.join(RES, "tables.md"), "w") as f:
    f.write("\n".join(md))

med = med_all[med_all.ksize == 3]            # charts 1-4 are for the 3x3 kernel


def shade(ax):
    ax.axvspan(PHYS, LOGICAL, color="#f2f2f2", zorder=0)
    ax.axvspan(LOGICAL, ax.get_xlim()[1], color="#e9e9e9", zorder=0)
    y = ax.get_ylim()[1]
    ax.text((PHYS * LOGICAL) ** 0.5, y, f"> {PHYS} physical cores (SMT)", rotation=90, va="top", ha="center",
            fontsize=7.5, color=INK2)
    ax.text((LOGICAL * ax.get_xlim()[1]) ** 0.5, y, f"> {LOGICAL} logical (oversubscribed)", rotation=90, va="top",
            ha="center", fontsize=7.5, color=INK2)


def workers_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(ns[0] / 1.2, ns[-1] * 1.2)
    ax.set_xlabel("Threads (OpenMP) / processes (MPI)")


big = med.loc[med.pixels.idxmax(), "image"]
g = med[med.image == big]
o, m = g[g.version == "omp"], g[g.version == "mpi"]
ns = sorted(o.workers)
r = g.iloc[0]
size = f"{r.w}x{r.h}, {r.c} ch, 3x3 kernel"

# ---- Chart 1: time vs workers (largest image) ----
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.axhline(r.seq_ms, color=C_SEQ, ls="--", lw=1.5, label=f"Sequential ({r.seq_ms:.0f} ms)")
ax.plot(o.workers, o.total_ms, "o-", color=C_OMP, label="OpenMP")
ax.plot(m.workers, m.total_ms, "s-", color=C_MPI, label="MPI total (scatter+halo+compute+gather)")
ax.plot(m.workers, m.compute_ms, "^-", color=C_MPIC, label="MPI compute only (max over ranks)")
workers_axis(ax, ns)
ax.set_ylim(0, r.seq_ms * 1.25)
ax.set_ylabel("Filter time (ms, median)")
ax.set_title(f"Time vs threads/processes - {big} ({size})", loc="left")
shade(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(RES, "chart1_time_vs_workers.png"))

# ---- Chart 2: speedup vs workers (largest image) ----
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(ns, ns, ":", color=C_IDEAL, lw=1.5, label="Ideal (linear)")
ax.plot(o.workers, o.speedup_total, "o-", color=C_OMP, label="OpenMP")
ax.plot(m.workers, m.speedup_total, "s-", color=C_MPI, label="MPI total")
ax.plot(m.workers, m.speedup_compute, "^-", color=C_MPIC, label="MPI compute only")
workers_axis(ax, ns)
ax.set_yscale("log", base=2)
ax.set_yticks([0.5, 1, 2, 4, 8, 16, 32])
ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
ax.set_ylim(0.5, ns[-1] * 1.3)
ax.set_ylabel("Speedup vs sequential")
ax.set_title(f"Speedup - {big} ({size})", loc="left")
shade(ax)
for s, dy in [(o, 8), (m, -14)]:
    best = s.loc[s.speedup_total.idxmax()]
    ax.annotate(f"{best.speedup_total:.2f}x", (best.workers, best.speedup_total), textcoords="offset points",
                xytext=(0, dy), ha="center", fontsize=8, color=INK)
ax.legend(loc="upper left", fontsize=8.5)
fig.text(0.01, 0.01, f"Note: MPI compute-only above {LOGICAL} processes overstates speedup: ranks are time-sliced on "
         f"{LOGICAL} logical CPUs,\nso their compute windows do not fully overlap. Use MPI total for the real speedup.",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(RES, "chart2_speedup.png"))

# ---- Chart 3: time vs image size (seq / best OMP / best MPI total) ----
rows = []
for img, gi in med.groupby("image", sort=False):
    oi, mi = gi[gi.version == "omp"], gi[gi.version == "mpi"]
    bo, bm = oi.loc[oi.total_ms.idxmin()], mi.loc[mi.total_ms.idxmin()]
    rows.append((gi.pixels.iloc[0] / 1e6, gi.seq_ms.iloc[0], bo.total_ms, int(bo.workers),
                 bm.total_ms, int(bm.workers), img))
sz = pd.DataFrame(rows, columns=["mp", "seq", "omp", "omp_n", "mpi", "mpi_n", "img"]).sort_values("mp")
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(sz.mp, sz.seq, "D--", color=C_SEQ, lw=1.5, label="Sequential")
ax.plot(sz.mp, sz.omp, "o-", color=C_OMP, label="Best OpenMP")
ax.plot(sz.mp, sz.mpi, "s-", color=C_MPI, label="Best MPI (total)")
for _, q in sz.iterrows():
    ax.annotate(f"{q.omp_n}", (q.mp, q.omp), textcoords="offset points", xytext=(-9, -12), fontsize=7, color=C_OMP)
    ax.annotate(f"{q.mpi_n}", (q.mp, q.mpi), textcoords="offset points", xytext=(5, 2), fontsize=7, color=C_MPI)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(sz.mp)
ax.set_xticklabels([q.img.replace(".png", "") + f" ({q.mp:.2f} MP)" for _, q in sz.iterrows()],
                   fontsize=7, rotation=30, ha="right")
ax.minorticks_off()
ax.set_xlabel("Image (megapixels, log scale)")
ax.set_ylabel("Filter time (ms, median, log scale)")
ax.set_title("Time vs image size, 3x3 kernel (small numbers = best thread/process count)", loc="left")
ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(RES, "chart3_time_vs_size.png"))

# ---- Chart 4: speedup vs workers for every image (OpenMP and MPI total) ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
imgs = list(sz.img)
blues = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # one hue, light->dark = size
for ax, ver, key, title in [(axes[0], "omp", "speedup_total", "OpenMP"),
                            (axes[1], "mpi", "speedup_total", "MPI (total time)")]:
    ax.plot(ns, ns, ":", color=C_IDEAL, lw=1.5, label="Ideal")
    for i, img in enumerate(imgs):
        gi = med[(med.image == img) & (med.version == ver)]
        ax.plot(gi.workers, gi[key], "o-", ms=5, color=blues[i % len(blues)], label=img.replace(".png", ""))
    workers_axis(ax, ns)
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_ylim(0.2, 24)
    ax.set_title(title, loc="left")
    shade(ax)
axes[0].set_ylabel("Speedup vs sequential")
axes[1].legend(loc="upper left", fontsize=7.5, title="image (small -> large)", title_fontsize=7.5)
fig.suptitle("Speedup by image size, 3x3 kernel", x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(os.path.join(RES, "chart4_speedup_by_size.png"))

# ================= Bonus: kernel sizes =================
ks_imgs = [i for i in med_all.image.unique() if med_all[med_all.image == i].ksize.nunique() > 1]
ks_imgs = sorted(ks_imgs, key=lambda i: med_all[med_all.image == i].pixels.iloc[0])
if ks_imgs:
    ksizes = sorted(med_all[med_all.image.isin(ks_imgs)].ksize.unique())
    greens = ["#9fe3cf", "#5fcfb0", "#00b894", "#00987a", "#006b56"]     # one hue, light->dark = kernel size
    kcol = {k: greens[i % len(greens)] for i, k in enumerate(ksizes)}

    # ---- Chart 5: speedup vs workers per kernel size (largest image that has several kernel sizes) ----
    kimg = ks_imgs[-1]
    gk = med_all[med_all.image == kimg]
    r = gk.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, ver, title in [(axes[0], "omp", "OpenMP"), (axes[1], "mpi", "MPI (total time)")]:
        ax.plot(ns, ns, ":", color=C_IDEAL, lw=1.5, label="Ideal")
        for k in ksizes:
            gi = gk[(gk.version == ver) & (gk.ksize == k)]
            ax.plot(gi.workers, gi.speedup_total, "o-", ms=5, color=kcol[k], label=f"{k}x{k}")
        workers_axis(ax, ns)
        ax.set_yscale("log", base=2)
        ax.set_yticks([0.5, 1, 2, 4, 8, 16])
        ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
        ax.set_ylim(0.5, 24)
        ax.set_title(title, loc="left")
        shade(ax)
    axes[0].set_ylabel("Speedup vs sequential (same kernel)")
    axes[1].legend(loc="upper left", fontsize=7.5, title="kernel size", title_fontsize=7.5)
    fig.suptitle(f"Speedup by kernel size - {kimg} ({r.w}x{r.h}, {r.c} ch)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "chart5_speedup_by_ksize.png"))

    # ---- Chart 6: sequential time vs kernel size, and MPI communication share at 16 processes ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    grays = ["#9c9c9c", "#666666", "#191919"]
    markers = ["o", "s", "D"]
    for i, img in enumerate(ks_imgs):
        gi = med_all[(med_all.image == img) & (med_all.version == "seq")].sort_values("ksize")
        axes[0].plot(gi.ksize, gi.total_ms, markers[i % 3] + "-", ms=5, color=grays[i % 3],
                     label=img.replace(".png", ""))
        mi = med_all[(med_all.image == img) & (med_all.version == "mpi") & (med_all.workers == 16)].sort_values("ksize")
        axes[1].plot(mi.ksize, 100 * (mi.total_ms - mi.compute_ms) / mi.total_ms, markers[i % 3] + "-", ms=5,
                     color=grays[i % 3], label=img.replace(".png", ""))
    for ax in axes:
        ax.set_xticks(ksizes)
        ax.set_xlabel("Kernel size (k x k)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Sequential time (ms, median, log scale)")
    axes[0].set_title("Sequential time grows with k^2", loc="left")
    axes[0].legend(fontsize=8)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Communication share of MPI total (%)")
    axes[1].set_title("MPI, 16 processes: (total - compute) / total", loc="left")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "chart6_time_vs_ksize.png"))

# ---- Fixed KSIZE=3 build (baseline) vs run-time ksize build, 3x3 kernel ----
base_csv = os.path.join(RES, "fixed3x3_baseline", "results.csv")
if os.path.exists(base_csv):
    b = pd.read_csv(base_csv)
    b["ksize"] = 3
    mb = medians(b)
    key = ["image", "version", "workers"]
    j = mb[key + ["pixels", "total_ms"]].merge(med[key + ["total_ms"]], on=key, suffixes=("_fixed", "_dyn"))
    j = j.sort_values(["pixels", "image", "version", "workers"])
    out = ["3x3 kernel, median ms (total time). 'fixed' = compile-time KSIZE build (results/fixed3x3_baseline/), "
           "'dynamic' = run-time ksize build. Ratio > 1 means the dynamic build is slower.", "",
           "| Image | Version | Workers | Fixed ms | Dynamic ms | Dynamic / fixed |", "|---|---|---|---|---|---|"]
    for _, q in j.iterrows():
        out.append(f"| {q.image} | {q.version} | {q.workers} | {q.total_ms_fixed:.3f} | {q.total_ms_dyn:.3f} | "
                   f"{q.total_ms_dyn / q.total_ms_fixed:.2f} |")
    with open(os.path.join(RES, "fixed_vs_dynamic.md"), "w") as f:
        f.write("\n".join(out) + "\n")

print("Wrote results_median.csv, tables.md, charts" + (", fixed_vs_dynamic.md" if os.path.exists(base_csv) else "")
      + " to", os.path.abspath(RES))
