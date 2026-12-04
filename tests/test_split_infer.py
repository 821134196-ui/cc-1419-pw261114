"""实验正确性的硬性约束测试。用 .venv/bin/python -m pytest 运行，无 pytest 时可直接 main 跑。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from split_infer.backends import NumpyBackend, PurePyBackend, TorchBackend, available_backends
from split_infer.dtypes import DTYPES, PrecisionMixError
from split_infer.model import TinyMLP, reference_forward, stage1_forward, stage2_forward
from split_infer.scheduler import ByteQuota, Request, Scheduler
from split_infer.transport import (
    TransferError,
    TransportChannel,
    decode_tensor,
    encode_tensor,
)

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def test_roundtrip_and_truncation_rejected():
    a = np.random.default_rng(1).normal(size=(7, 48)).astype(np.float16)
    buf = encode_tensor(a)
    assert np.array_equal(decode_tensor(buf), a)
    for cut_frac in (0.1, 0.5, 0.9):
        cut = buf[: max(4, int(len(buf) * cut_frac))]
        try:
            decode_tensor(cut)
        except (TransferError, ValueError):
            pass
        else:
            raise AssertionError("截断帧必须无法还原")


@case
def test_precision_guard_blocks_mixing():
    model = TinyMLP()
    x32 = np.zeros((3, model.config.d0), dtype=np.float32)
    p16 = {k: v.astype(np.float16) for k, v in model.stage1_params().items()}
    try:
        stage1_forward(x32, p16, "fp32")
    except PrecisionMixError:
        pass
    else:
        raise AssertionError("fp32 输入配 fp16 参数必须被拒绝")
    # 同精度正常
    z = stage1_forward(x32, {k: v.astype(np.float32) for k, v in model.stage1_params().items()}, "fp32")
    assert str(z.dtype) == "float32"


@case
def test_all_backends_match_reference_both_precisions():
    model = TinyMLP()
    rng = np.random.default_rng(3)
    x = rng.normal(size=(16, model.config.d0)).astype(np.float32)
    for backend in available_backends():
        for p in ("fp32", "fp16"):
            xp = x.astype(DTYPES[p])
            s1p = {k: v.astype(DTYPES[p]) for k, v in model.stage1_params().items()}
            s2p = {k: v.astype(DTYPES[p]) for k, v in model.stage2_params().items()}
            z = stage1_forward(xp, s1p, p)
            y = backend.stage2(z, s2p, p)
            ref = reference_forward(x, model, p)
            tol = 1e-5 if p == "fp32" else 4e-2
            assert str(y.dtype) == str(DTYPES[p]), f"{backend.name} 输出精度漂移"
            assert np.allclose(y, ref, rtol=tol, atol=tol), f"{backend.name}/{p} 与基线不符"


@case
def test_backend_rejects_mixed_precision():
    for backend in (NumpyBackend(), PurePyBackend()):
        z = np.zeros((2, 4), dtype=np.float32)
        p = {"w3": np.zeros((4, 4), np.float16), "b3": np.zeros(4, np.float16),
             "w4": np.zeros((4, 4), np.float16), "b4": np.zeros(4, np.float16)}
        try:
            backend.stage2(z, p, "fp32")
        except PrecisionMixError:
            pass
        else:
            raise AssertionError(f"{backend.name} 必须拒绝混用精度")


@case
def test_quota_forces_recompute_path():
    model = TinyMLP()
    backends = available_backends()
    sched = Scheduler(model, backends, TransportChannel(), ByteQuota(total_bytes=0))
    x = np.random.default_rng(4).normal(size=(8, model.config.d0)).astype(np.float32)
    r = sched.run_request(Request(0, x, "fp32"))
    assert r.planned_path == "recompute" and r.final_path == "recompute"
    assert r.output_correct and r.target_stage1_sec > 0


@case
def test_failed_transfer_falls_back_same_precision_and_backend():
    model = TinyMLP()
    backends = available_backends()
    channel = TransportChannel(fail_schedule=frozenset({2}), fail_fraction=0.5)
    sched = Scheduler(model, backends, channel, ByteQuota(total_bytes=10**12))
    x = np.random.default_rng(5).normal(size=(8, model.config.d0)).astype(np.float32)
    r = sched.run_request(Request(2, x, "fp16"))
    assert r.planned_path == "transfer"
    assert r.fallback_from_failed_transfer and r.final_path == "recompute"
    assert r.precision == "fp16"
    assert r.backend == backends[2 % len(backends)].name  # 回退不换后端
    assert r.output_correct and r.fail_fraction == 0.5
    assert "回退" in r.notes


@case
def test_successful_transfer_uses_backend_rotation_and_correctness():
    model = TinyMLP()
    backends = available_backends()
    sched = Scheduler(model, backends, TransportChannel(), ByteQuota(total_bytes=10**12))
    seen = set()
    for rid in range(6):
        x = np.random.default_rng(10 + rid).normal(size=(5, model.config.d0)).astype(np.float32)
        p = "fp32" if rid % 2 == 0 else "fp16"
        r = sched.run_request(Request(rid, x, p))
        assert r.final_path == "transfer" and r.output_correct
        seen.add(r.backend)
    assert len(seen) >= 2, "两种后端都应被实际使用"


@case
def test_wire_bytes_scale_with_dtype_and_rows():
    model = TinyMLP()
    sched = Scheduler(model, available_backends(), TransportChannel(), ByteQuota(total_bytes=10**12))
    def one(n, p):
        x = np.zeros((n, model.config.d0), dtype=DTYPES[p])
        return sched.run_request(Request(100 + n + (1 if p == "fp16" else 0), x, p))
    r32 = one(64, "fp32")
    r16 = one(64, "fp16")
    assert r32.wire_bytes > r16.wire_bytes  # fp32 激活是 fp16 的两倍
    assert r32.activation_bytes == 2 * r16.activation_bytes


def main() -> int:
    failures = 0
    for fn in CASES:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
