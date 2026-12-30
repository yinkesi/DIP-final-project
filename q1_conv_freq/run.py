"""在仓库根目录运行 python q1_conv_freq/run.py。"""
import csv
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from convolution import direct, separable, gaussian, SMOOTH, DIFF

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/q1_1"
SIZES = (5, 15, 31)
MODES = ("constant", "edge")
REPEATS = 8


def measure(a, b):
    # 预热并保留浮点结果。计时不包含构造卷积核、误差计算、读写和绘图。
    x, y = a(), b()
    times = np.empty((REPEATS, 2))
    for r in range(REPEATS):
        for idx in ((0, 1) if r % 2 == 0 else (1, 0)):
            fn = (a, b)[idx]
            start = perf_counter_ns()
            fn()
            times[r, idx] = (perf_counter_ns() - start) / 1e6
    return x, y, times


def save_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def panel(name, rows):
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.55*len(rows)),
                             squeeze=False, layout="constrained")
    for axrow, row in zip(axes, rows):
        for ax, (title, im) in zip(axrow, row):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(title)
            ax.axis("off")
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def plot_time(stats):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for col, mode in enumerate(MODES):
        ax, ratio = axes[:, col]
        records = [r for r in stats if r[0] == mode and isinstance(r[1], int)]
        for i, label, color in [(4, "Direct", "#255aa1"), (5, "Separable", "#c45619")]:
            bars = ax.bar(np.arange(3)+(i-4.5)*0.38, [r[i] for r in records],
                          width=.38, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(xticks=range(3), xticklabels=SIZES, ylabel="Mean time (ms)",
               title=["Zero padding", "Edge replication"][col])
        ax.margins(y=.2)
        ratio.plot(SIZES, [r[6] for r in records], "o-", label="Measured")
        ratio.plot(SIZES, np.array(SIZES)/2, "s--", label="K / 2")
        ratio.set(xticks=SIZES, ylabel="Speedup (x)", ylim=(0, None))
        for a in (ax, ratio):
            a.set_xlabel("Kernel size K")
            a.legend(loc="upper left")
    fig.savefig(OUT / "timing.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    im = cv2.imdecode(np.fromfile(ROOT / "data/q1/lena_512.png", np.uint8), -1)
    assert im.shape == (512, 512)
    im = im.astype(np.float64)
    stats, raw, blur, gradients = [], [], {}, []
    for mode in MODES:
        for k in (*SIZES, "SobelX", "SobelY"):
            if isinstance(k, int):
                v, kernel = gaussian(k)
                u = v
            else:
                v, u = (SMOOTH, DIFF) if k == "SobelX" else (DIFF, SMOOTH)
                kernel = np.outer(v, u)
            x, y, times = measure(lambda: direct(im, kernel, mode),
                                  lambda: separable(im, v, u, mode))
            err = x - y
            np.testing.assert_allclose(x, y, atol=1e-9, rtol=0)
            a, b = times.mean(axis=0)
            stats.append([mode, k, np.abs(err).max(), np.sqrt(np.mean(err**2)),
                          a, b, a/b, k/2 if isinstance(k, int) else ""])
            raw.extend([mode, k, i+1, *row] for i, row in enumerate(times))
            if isinstance(k, int):
                blur[mode, k] = x
            elif k == "SobelX":
                gx = x
            else:
                gradients.append((mode, gx, x, np.hypot(gx, x)))
    save_csv("summary.csv", "mode kernel max_abs rmse direct_ms separable_ms speedup theory", stats)
    save_csv("runs.csv", "mode kernel trial direct_ms separable_ms", raw)
    panel("gaussian.png", [[(f"{m} | K={k}", blur[m,k]) for k in SIZES] for m in MODES])
    panel("border.png", [[(label, data[:100, :100]) for label, data in
                          [("Original", im), ("Zero | K=31", blur["constant",31]),
                           ("Replicate | K=31", blur["edge",31])]]])
    peak = max(np.max(np.abs(g)) for _, gx, gy, _ in gradients for g in (gx, gy))
    mag = max(m.max() for _, _, _, m in gradients)
    panel("sobel.png", [[(f"{mode} | Gx", 127.5*(1+gx/peak)),
                         (f"{mode} | Gy", 127.5*(1+gy/peak)),
                         (f"{mode} | Magnitude", 255*m/mag)]
                        for mode, gx, gy, m in gradients])
    plot_time(stats)
    print((OUT / "summary.csv").read_text())


if __name__ == "__main__":
    main()
