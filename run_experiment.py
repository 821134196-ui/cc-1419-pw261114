"""端到端实验驱动。

场景：
  * 一组大小不一的请求（tiny -> large），fp32/fp16 交错；
  * 传输额度有限：额度够时传中间激活，耗尽后自动改为目标端重算；
  * 部分请求的激活传输在半途被切断（50% 处），验证回退到重算且精度/后端不变；
  * 阶段 2 在 numpy / torch 两个后端间逐请求轮换（purepy 作为第三后端兜底）；
  * 逐请求与同精度整模型基线核对，并记录内存（核算+RSS）、线字节、等待/计算时间。

用法：.venv/bin/python -I run_experiment.py [--quota-mb N] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from split_infer.backends import available_backends
from split_infer.dtypes import DTYPES
from split_infer.metrics import params_bytes
from split_infer.model import TinyMLP
from split_infer.scheduler import ByteQuota, Request, Scheduler
from split_infer.transport import TransportChannel, activation_bytes

# (行数标签, 行数) —— 故意拉开差距，让激活字节随规模明显变化
ROW_SIZES = [
    ("tiny", 4),
    ("small", 16),
    ("medium", 64),
    ("large", 128),
    ("xlarge", 256),
]
FAIL_RIDS = frozenset({1, 5, 9})  # 这些请求的“激活传输”在半途失败
FAIL_FRACTION = 0.5


def build_requests(model: TinyMLP) -> list[tuple[str, Request]]:
    rng = np.random.default_rng(2026)
    out: list[tuple[str, Request]] = []
    rid = 0
    for repeat in range(2):  # 两轮，共 10 个请求
        for label, n in ROW_SIZES:
            x = rng.normal(size=(n, model.config.d0)).astype(np.float32)
            precision = "fp32" if rid % 2 == 0 else "fp16"
            out.append((f"{label}#{repeat}", Request(rid, x, precision)))
            rid += 1
    return out


def fmt_bytes(n: float) -> str:
    if n < 1024:
        return f"{n:.0f}B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f}KB"
    return f"{n / 1024 ** 2:.2f}MB"


def fmt_ms(sec: float) -> str:
    return f"{sec * 1000:.3f}ms"


def print_table(rows: list[dict]) -> None:
    cols = [
        ("请求", "label", 10),
        ("N", "n_rows", 6),
        ("精度", "precision", 5),
        ("计划", "planned_path", 9),
        ("最终", "final_path", 9),
        ("回退", "fallback", 6),
        ("后端", "backend", 7),
        ("正确", "ok", 5),
        ("maxErr", "max_abs_err_vs_ref", 9),
        ("线字节", "wire_bytes", 10),
        ("模型等待", "wait_model", 10),
        ("墙钟等待", "wait_wall", 10),
        ("边端s1", "edge_s1", 9),
        ("目标s1", "target_s1", 9),
        ("目标s2", "target_s2", 9),
        ("目标峰值(核算)", "target_peak", 13),
        ("RSS增量", "rss_delta", 10),
        ("额度余量", "quota_left", 11),
    ]
    header = " | ".join(name.ljust(width) for name, _, width in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        line = []
        for _, key, width in cols:
            v = r[key]
            if key in ("wire_bytes", "target_peak", "rss_delta", "quota_left"):
                s = fmt_bytes(v)
            elif key in ("wait_model", "wait_wall", "edge_s1", "target_s1", "target_s2"):
                s = fmt_ms(v)
            elif key == "max_abs_err_vs_ref":
                s = f"{v:.2e}"
            else:
                s = str(v)
            line.append(s.ljust(width))
        print(" | ".join(line))


def summarize(results: list[dict]) -> dict:
    def stats(key: str, predicate) -> dict:
        vals = [r[key] for r in results if predicate(r)]
        if not vals:
            return {}
        return {
            "n": len(vals),
            "mean": statistics.mean(vals),
            "median": statistics.median(vals),
            "max": max(vals),
            "sum": sum(vals),
        }

    transfer = lambda r: r["final_path"] == "transfer"
    recompute = lambda r: r["final_path"] == "recompute"
    summary = {
        "by_path": {
            "transfer": {
                "wire_bytes": stats("wire_bytes", transfer),
                "target_peak_accounted_bytes": stats("target_peak_accounted_bytes", transfer),
                "target_peak_rss_delta_bytes": stats("target_peak_rss_delta_bytes", transfer),
                "transfer_wait_model_sec": stats("transfer_wait_model_sec", transfer),
                "target_stage1_sec": stats("target_stage1_sec", transfer),
                "target_stage2_sec": stats("target_stage2_sec", transfer),
                "total_target_time_sec": stats(
                    "total_target_time_sec", transfer
                ),
            },
            "recompute": {
                "wire_bytes": stats("wire_bytes", recompute),
                "target_peak_accounted_bytes": stats("target_peak_accounted_bytes", recompute),
                "target_peak_rss_delta_bytes": stats("target_peak_rss_delta_bytes", recompute),
                "transfer_wait_model_sec": stats("transfer_wait_model_sec", recompute),
                "target_stage1_sec": stats("target_stage1_sec", recompute),
                "target_stage2_sec": stats("target_stage2_sec", recompute),
                "total_target_time_sec": stats(
                    "total_target_time_sec", recompute
                ),
            },
        },
        "by_backend": {},
        "n_correct": sum(1 for r in results if r["output_correct"]),
        "n_requests": len(results),
        "n_fallbacks": sum(1 for r in results if r["fallback_from_failed_transfer"]),
    }
    for backend in sorted({r["backend"] for r in results}):
        bk = lambda r, b=backend: r["backend"] == b
        summary["by_backend"][backend] = {
            "requests": stats("wire_bytes", bk)["n"],
            "stage2_sec_mean": stats("target_stage2_sec", bk)["mean"],
            "correct": all(r["output_correct"] for r in results if bk(r)),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota-mb", type=float, default=0.09,
                    help="传输额度（MB）；耗尽后调度器改走重算")
    ap.add_argument("--bandwidth-kbps", type=float, default=512.0,
                    help="模拟通道带宽（KB/s）")
    ap.add_argument("--latency-ms", type=float, default=2.0)
    ap.add_argument("--out", type=str, default="results/experiment_results.json")
    args = ap.parse_args()

    model = TinyMLP()
    backends = available_backends()
    print("可用阶段2后端：", [b.name for b in backends])
    print(f"模型参数总量：{model.n_params()} 个；"
          f"边端常驻 {fmt_bytes(params_bytes(model.stage1_params()))}（fp32 基准），"
          f"目标端常驻 {fmt_bytes(params_bytes(model.stage2_params()))}（fp32 基准）\n")

    channel = TransportChannel(
        bandwidth_bytes_per_sec=args.bandwidth_kbps * 1024,
        fixed_latency_sec=args.latency_ms / 1000,
        fail_schedule=FAIL_RIDS,
        fail_fraction=FAIL_FRACTION,
    )
    quota = ByteQuota(total_bytes=int(args.quota_mb * 1024 * 1024))
    sched = Scheduler(model, backends, channel, quota)
    requests = build_requests(model)

    raw_results = []
    for label, req in requests:
        r = sched.run_request(req)
        d = r.to_dict()
        d["label"] = label
        d["total_target_time_sec"] = (
            d["target_stage1_sec"] + d["target_stage2_sec"] + d["transfer_wait_model_sec"]
        )
        raw_results.append(d)

    table_rows = [
        {
            "label": r["label"],
            "n_rows": r["n_rows"],
            "precision": r["precision"],
            "planned_path": r["planned_path"],
            "final_path": r["final_path"],
            "fallback": "是" if r["fallback_from_failed_transfer"] else "",
            "backend": r["backend"],
            "ok": "✓" if r["output_correct"] else "✗",
            "max_abs_err_vs_ref": r["max_abs_err_vs_ref"],
            "wire_bytes": r["wire_bytes"],
            "wait_model": r["transfer_wait_model_sec"],
            "wait_wall": r["transfer_wallclock_sec"],
            "edge_s1": r["edge_stage1_sec"],
            "target_s1": r["target_stage1_sec"],
            "target_s2": r["target_stage2_sec"],
            "target_peak": r["target_peak_accounted_bytes"],
            "rss_delta": r["target_peak_rss_delta_bytes"],
            "quota_left": r["quota_remaining_after"],
        }
        for r in raw_results
    ]
    print_table(table_rows)

    summary = summarize(raw_results)
    print("\n===== 按最终路径汇总（均值）=====")
    for path, blob in summary["by_path"].items():
        print(f"\n[{path}] n={blob['wire_bytes']['n']}")
        for metric, label_ in (
            ("wire_bytes", "线字节"),
            ("target_peak_accounted_bytes", "目标端峰值内存(核算)"),
            ("target_peak_rss_delta_bytes", "目标端RSS增量"),
            ("transfer_wait_model_sec", "传输等待(模型)"),
            ("target_stage1_sec", "目标端阶段1耗时"),
            ("target_stage2_sec", "目标端阶段2耗时"),
            ("total_target_time_sec", "目标端总耗时(含等待)"),
        ):
            st = blob[metric]
            if st:
                val = fmt_bytes(st["mean"]) if "bytes" in metric else fmt_ms(st["mean"])
                print(f"  {label_:<24} 均值 {val:>10}   中位/最大见 JSON")

    print("\n===== 按后端汇总 =====")
    for name, blob in summary["by_backend"].items():
        print(f"  {name:<7} 请求数={blob['requests']}  阶段2均耗时={fmt_ms(blob['stage2_sec_mean'])}"
              f"  全部正确={blob['correct']}")

    print(f"\n正确性：{summary['n_correct']}/{summary['n_requests']} 与同精度基线一致；"
          f"半途失败回退 {summary['n_fallbacks']} 次")
    for r in raw_results:
        if r["notes"]:
            print(f"  rid={r['rid']} ({r['label']}): {r['notes']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"config": {"quota_bytes": quota.total_bytes,
                    "bandwidth_bytes_per_sec": channel.bandwidth,
                    "fixed_latency_sec": channel.fixed_latency,
                    "fail_rids": sorted(FAIL_RIDS), "fail_fraction": FAIL_FRACTION,
                    "backends": [b.name for b in backends]},
         "requests": raw_results, "summary": summary},
        ensure_ascii=False, indent=2,
    ))
    print(f"\n明细已写入 {out}")
    return 0 if summary["n_correct"] == summary["n_requests"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
