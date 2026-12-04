"""调度器：逐请求决定“传中间张量”还是“目标端重算”，并在传输半途失败时回退。"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .backends import Backend, UnavailableBackend
from .dtypes import DTYPES, ensure_same_precision
from .metrics import AccountedMemory, MemorySampler, Timer, params_bytes, tensor_bytes
from .model import TinyMLP, reference_forward, stage1_forward
from .transport import (
    TransportChannel,
    activation_bytes,
    decode_tensor,
    encode_tensor,
)


@dataclass
class Request:
    rid: int
    x: np.ndarray
    precision: str  # "fp32" | "fp16" —— 整请求固定，路径切换也不允许改变它


@dataclass
class ByteQuota:
    """传输额度（线字节预算）。剩余额度够传中间激活就传，否则改走重算。"""

    total_bytes: int
    remaining_bytes: int = -1

    def __post_init__(self) -> None:
        if self.remaining_bytes < 0:
            self.remaining_bytes = self.total_bytes

    def can_afford(self, need: int) -> bool:
        return self.remaining_bytes >= need

    def charge(self, n: int) -> None:
        self.remaining_bytes -= n


@dataclass
class RequestResult:
    rid: int
    n_rows: int
    precision: str
    planned_path: str          # 调度决策：transfer | recompute
    final_path: str            # 实际完成路径（失败回退后变为 recompute）
    fallback_from_failed_transfer: bool
    backend: str               # 最终后端
    output_correct: bool
    max_abs_err_vs_ref: float
    wire_bytes: int
    transfer_wait_model_sec: float
    transfer_wallclock_sec: float
    edge_stage1_sec: float
    target_stage1_sec: float   # 重算路径才有，否则 0
    target_stage2_sec: float
    edge_peak_accounted_bytes: int
    target_peak_accounted_bytes: int
    target_peak_rss_delta_bytes: int
    activation_bytes: int
    input_frame_bytes: int
    quota_remaining_after: int
    fail_fraction: float | None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Scheduler:
    def __init__(
        self,
        model: TinyMLP,
        backends: list[Backend],
        channel: TransportChannel,
        quota: ByteQuota,
    ):
        if len(backends) < 2:
            raise ValueError("阶段 2 至少需要两个可用后端")
        self.model = model
        self.backends = backends
        self.channel = channel
        self.quota = quota
        # 按精度缓存两侧 cast 后的参数；cast 只发生在请求精度边界，之后全程同精度
        self._edge_params: dict[str, dict[str, np.ndarray]] = {}
        self._tgt_s2_params: dict[str, dict[str, np.ndarray]] = {}
        self._tgt_s1_params: dict[str, dict[str, np.ndarray]] = {}
        self.mem = AccountedMemory()
        # 常驻参数计入两侧内存基线
        for p in DTYPES:
            self._edge_params[p] = {k: v.astype(DTYPES[p]) for k, v in model.stage1_params().items()}
            self._tgt_s2_params[p] = {k: v.astype(DTYPES[p]) for k, v in model.stage2_params().items()}
            self._tgt_s1_params[p] = {k: v.astype(DTYPES[p]) for k, v in model.stage1_params().items()}
            self.mem.edge_add(params_bytes(self._edge_params[p]))
            self.mem.target_add(params_bytes(self._tgt_s2_params[p]))

    def _pick_backend(self, rid: int) -> Backend:
        # 逐请求轮换，保证两种后端都被真实使用；回退不换后端
        return self.backends[rid % len(self.backends)]

    def _ref(self, req: Request) -> np.ndarray:
        return reference_forward(req.x, self.model, req.precision)

    def run_request(self, req: Request) -> RequestResult:
        p = req.precision
        if p not in DTYPES:
            raise ValueError(f"未知精度 {p!r}")
        backend = self._pick_backend(req.rid)
        x = req.x.astype(DTYPES[p])
        n_rows = x.shape[0]
        z_shape = (n_rows, self.model.config.hidden)
        act_bytes = activation_bytes(z_shape, p)
        input_frame = encode_tensor(x)
        input_frame_bytes = len(input_frame)

        # ---- 边缘端阶段 1 -------------------------------------------------
        edge_base = self.mem.edge_bytes
        self.mem.edge_add(tensor_bytes(x))
        t = Timer()
        with t:
            z = stage1_forward(x, self._edge_params[p], p)
        edge_s1_sec = t.elapsed
        self.mem.edge_add(tensor_bytes(z))
        edge_peak = max(self.mem.edge_peak, self.mem.edge_bytes)

        # ---- 额度决策 -----------------------------------------------------
        planned = "transfer" if self.quota.can_afford(act_bytes) else "recompute"

        wire_bytes = 0
        wait_model = 0.0
        wait_wall = 0.0
        fail_fraction: float | None = None
        fallback = False
        target_s1_sec = 0.0
        notes = ""
        z_at_target: np.ndarray | None = None
        x_target: np.ndarray | None = None

        # 目标端工作区间内采样 RSS 峰值
        with MemorySampler() as rss:
            if planned == "transfer":
                t = Timer()
                with t:
                    frame, rec = self.channel.send(req.rid, z)
                wait_wall += t.elapsed
                wire_bytes += rec.bytes_on_wire
                wait_model += rec.wait_seconds
                self.quota.charge(rec.bytes_on_wire)
                if rec.fail_fraction is not None:
                    fail_fraction = rec.fail_fraction
                if rec.delivered:
                    z_at_target = decode_tensor(frame)
                    self.mem.target_add(tensor_bytes(z_at_target))
                else:
                    # 半途失败：截断帧无法还原 -> 回退到“传输入、目标端重算”，
                    # 同一请求、同一精度、同一后端，绝不允许借回退切换精度。
                    fallback = True
                    notes = "传输半途失败，截断帧被拒收，回退为目标端重算"
                    z_at_target = None
            if z_at_target is None:
                # 重算路径（含失败回退）：把原始输入送到目标端
                t = Timer()
                with t:
                    in_frame, in_rec = self.channel.send(
                        req.rid + 10_000, x
                    )  # 不同 id，不命中故障表
                wait_wall += t.elapsed
                wait_model += in_rec.wait_seconds
                wire_bytes += in_rec.bytes_on_wire
                self.quota.charge(in_rec.bytes_on_wire)
                x_target = decode_tensor(in_frame)
                # 精度守卫：重算入参必须仍是请求精度
                ensure_same_precision(p, x_target=str(x_target.dtype))
                self.mem.target_add(tensor_bytes(x_target))
                t = Timer()
                with t:
                    z_at_target = stage1_forward(x_target, self._tgt_s1_params[p], p)
                target_s1_sec = t.elapsed
                self.mem.target_add(tensor_bytes(z_at_target))

            # ---- 目标端阶段 2（选定后端）----------------------------------
            t = Timer()
            with t:
                try:
                    y = backend.stage2(z_at_target, self._tgt_s2_params[p], p)
                except UnavailableBackend as exc:
                    # 后端在该精度上不可用 -> 换后端仍然保持同一精度
                    notes += f"；{backend.name} 不可用（{exc}），同精度切换后端"
                    backend = next(b for b in self.backends if b is not backend)
                    y = backend.stage2(z_at_target, self._tgt_s2_params[p], p)
            target_s2_sec = t.elapsed
            target_peak = max(self.mem.target_peak, self.mem.target_bytes)
            # 释放本请求在目标端的临时张量（s1/s2 常驻参数不释放）
            self.mem.target_free(tensor_bytes(z_at_target))
            if x_target is not None:
                self.mem.target_free(tensor_bytes(x_target))

        # ---- 逐请求正确性核对 ---------------------------------------------
        ref = self._ref(req)
        ensure_same_precision(p, y=str(y.dtype), reference=str(ref.dtype))
        tol = {"fp32": 1e-5, "fp16": 3e-2}[p]
        max_err = float(np.max(np.abs(y.astype(np.float32) - ref.astype(np.float32))))
        ok = bool(np.allclose(y, ref, rtol=tol, atol=tol))

        # 释放边缘端本请求的临时张量（参数常驻）
        self.mem.edge_free(tensor_bytes(x))
        self.mem.edge_free(tensor_bytes(z))

        return RequestResult(
            rid=req.rid,
            n_rows=n_rows,
            precision=p,
            planned_path=planned,
            final_path="recompute" if (planned == "recompute" or fallback) else "transfer",
            fallback_from_failed_transfer=fallback,
            backend=backend.name,
            output_correct=ok,
            max_abs_err_vs_ref=max_err,
            wire_bytes=wire_bytes,
            transfer_wait_model_sec=wait_model,
            transfer_wallclock_sec=wait_wall,
            edge_stage1_sec=edge_s1_sec,
            target_stage1_sec=target_s1_sec,
            target_stage2_sec=target_s2_sec,
            edge_peak_accounted_bytes=max(edge_peak, edge_base),
            target_peak_accounted_bytes=target_peak,
            target_peak_rss_delta_bytes=max(0, rss.peak_delta),
            activation_bytes=act_bytes,
            input_frame_bytes=input_frame_bytes,
            quota_remaining_after=max(0, self.quota.remaining_bytes),
            fail_fraction=fail_fraction,
            notes=notes,
        )
