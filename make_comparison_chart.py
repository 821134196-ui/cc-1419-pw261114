"""配对扫描：同一输入规模下分别强制走 transfer / recompute，各重复多次取稳定计时，
再渲染 2x2 小多联 PNG（线字节、目标端峰值内存、传输等待、目标端总耗时）。

输出：
  results/path_sweep.json
  results/path_comparison.png
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from split_infer.backends import available_backends
from split_infer.dtypes import DTYPES
from split_infer.metrics import params_bytes
from split_infer.model import TinyMLP
from split_infer.scheduler import ByteQuota, Request, Scheduler
from split_infer.transport import TransportChannel

ROW_SIZES = [8, 16, 32, 64, 128, 256]
PRECISION = "fp32"
REPEATS = 5
BANDWIDTH_KBPS = 512.0
LATENCY_MS = 2.0

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#1f1e1c"
MUTED = "#6f6c66"
GRID = "#e3e1db"
SURFACE = "#fcfcfb"


def run_path(model, backends, n_rows: int, force: str, seed: int) -> dict:
    """force='transfer' 给无限额度；force='recompute' 给零额度。通道无故障。"""
    quota = ByteQuota(total_bytes=10**12) if force == "transfer" else ByteQuota(total_bytes=0)
    channel = TransportChannel(
        bandwidth_bytes_per_sec=BANDWIDTH_KBPS * 1024,
        fixed_latency_sec=LATENCY_MS / 1000,
    )
    sched = Scheduler(model, backends, channel, quota)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, model.config.d0)).astype(DTYPES[PRECISION])
    r = sched.run_request(Request(rid=0, x=x, precision=PRECISION))
    assert r.final_path == force, f"强制 {force} 失败，实际 {r.final_path}"
    assert r.output_correct
    return r.to_dict()


def median_metric(samples: list[dict], key: str) -> float:
    return statistics.median(s[key] for s in samples)


def main() -> int:
    model = TinyMLP()
    backends = available_backends()
    # 计时稳定：rid=0 在轮换表中恒命中首位后端（即 numpy），后端差异由主实验单独统计
    assert backends[0].name == "numpy"

    sweep = []
    for n in ROW_SIZES:
        per_path = {}
        for force in ("transfer", "recompute"):
            samples = [run_path(model, backends, n, force, seed=1000 + n * 7 + k)
                       for k in range(REPEATS)]
            per_path[force] = {
                "wire_bytes": median_metric(samples, "wire_bytes"),
                "target_peak_accounted_bytes": median_metric(samples, "target_peak_accounted_bytes"),
                "transfer_wait_model_sec": median_metric(samples, "transfer_wait_model_sec"),
                "target_stage1_sec": median_metric(samples, "target_stage1_sec"),
                "target_stage2_sec": median_metric(samples, "target_stage2_sec"),
            }
            per_path[force]["total_target_time_sec"] = (
                per_path[force]["transfer_wait_model_sec"]
                + per_path[force]["target_stage1_sec"]
                + per_path[force]["target_stage2_sec"]
            )
        sweep.append({"n_rows": n, "paths": per_path})
        t, rc = per_path["transfer"], per_path["recompute"]
        print(
            f"N={n:>4} | wire  {t['wire_bytes']:>7.0f} vs {rc['wire_bytes']:>7.0f} B"
            f" | peak  {t['target_peak_accounted_bytes']:>7.0f} vs {rc['target_peak_accounted_bytes']:>7.0f} B"
            f" | total {t['total_target_time_sec'] * 1000:>7.2f} vs {rc['total_target_time_sec'] * 1000:>7.2f} ms"
        )

    Path("results").mkdir(exist_ok=True)
    Path("results/path_sweep.json").write_text(json.dumps(
        {"precision": PRECISION, "repeats": REPEATS,
         "bandwidth_kbps": BANDWIDTH_KBPS, "latency_ms": LATENCY_MS,
         "sweep": sweep}, ensure_ascii=False, indent=2))

    # ---------------- 绘图：2x2 小多联，每面板一个度量，单轴 ----------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    x = np.arange(len(ROW_SIZES))
    width = 0.38

    def series(panel_path_key: str):
        t = [s["paths"]["transfer"][panel_path_key] for s in sweep]
        r = [s["paths"]["recompute"][panel_path_key] for s in sweep]
        return t, r

    panels = [
        ("wire_bytes", "Wire bytes per request (B)", False),
        ("target_peak_accounted_bytes", "Target-side peak accounted memory (B)", False),
        ("transfer_wait_model_sec", "Modeled transfer wait (ms)", True),
        ("total_target_time_sec", "Total target-side time incl. wait (ms)", True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURFACE)
    for ax, (key, title, is_time) in zip(axes.flat, panels):
        t_vals, r_vals = series(key)
        if is_time:
            t_vals = [v * 1000 for v in t_vals]
            r_vals = [v * 1000 for v in r_vals]
        b1 = ax.bar(x - width / 2, t_vals, width, label="Transfer activation",
                    color=BLUE, edgecolor="none", zorder=3)
        b2 = ax.bar(x + width / 2, r_vals, width, label="Recompute at target",
                    color=ORANGE, edgecolor="none", zorder=3)
        ax.set_title(title, fontsize=11, color=INK, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in ROW_SIZES])
        ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(length=0)
        # 只在末面板放图例（两序列在所有面板含义一致，颜色跟随实体不随排名）
        if key == "total_target_time_sec":
            ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.suptitle(
        f"Transfer vs recompute across input sizes ({PRECISION}, "
        f"{BANDWIDTH_KBPS:.0f} KB/s modeled link, median of {REPEATS} runs)",
        fontsize=12.5, color=INK, y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png = Path("results/path_comparison.png")
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    print(f"\n图已写入 {out_png}")

    # 交叉点：重算总耗时首次低于传输的规模
    for s in sweep:
        t_tot = s["paths"]["transfer"]["total_target_time_sec"]
        r_tot = s["paths"]["recompute"]["total_target_time_sec"]
        s["recompute_faster"] = r_tot < t_tot
    cross = next((s["n_rows"] for s in sweep if s["recompute_faster"]), None)
    print("重算总耗时首次更优的 N =", cross)
    Path("results/path_sweep.json").write_text(json.dumps(
        {"precision": PRECISION, "repeats": REPEATS,
         "bandwidth_kbps": BANDWIDTH_KBPS, "latency_ms": LATENCY_MS,
         "recompute_faster_first_n": cross, "sweep": sweep},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
