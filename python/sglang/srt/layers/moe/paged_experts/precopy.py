"""Pre-copy of the next MoE layer's predicted experts.

A decode step pages a layer's missing experts in only after the layer has routed, so every page-in
sits on the critical path. With pre-copy, after a layer's gather a side stream applies the next MoE
layer's router to this layer's input (one GEMV), and ``paged_experts_precopy_plan`` gives the next
layer's best predicted experts that are in none of its slots (margin over the (top_k + 1)-th above
``MARGIN``, at most ``MAX_COPIES``) that layer's least recently used slots outside the prediction,
moving its device residency as its decide would; the gather copies them from the pinned store at a
narrow grid (``copy_blocks``), beside this layer's compute. The next layer joins the
side stream before it routes (``join``), so its decide sees the copied experts as resident. A right
prediction takes a page-in off the critical path; a wrong one costs its copy and its victim slot.

Installed for every pair of consecutive paged MoE layers whose second one routes by plain softmax
top-k (the routers it was measured on: Qwen3-Next, Qwen3-30B); other layers are skipped and logged.
Runs in full decode graphs and, on CUDA, eager steps with a device executor. XPU pre-copy
is opt-in, plans on the main stream, and copies at most one expert on the side stream.
Breakable graphs can split the fork from its join.
"""

from __future__ import annotations

import logging
import mmap
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Lock
from typing import List, Optional

import torch

from sglang.srt.utils.device import (
    create_device_stream,
    device_stream_context,
    get_device_core_count,
    is_device_stream_capturing,
)

logger = logging.getLogger(__name__)

# Measured on an RTX 5070 Ti (70 SMs): softmax margin 0, at most 3 copies per layer. A copy at 32
# blocks (about half the SMs) overlaps a Marlin layer's compute at -1.6 % of its bandwidth; 256
# blocks slow the layer 1.7-2x.
MARGIN, MAX_COPIES, MAX_BLOCKS = 0.0, 3, 32


def copy_blocks(core_count: int) -> int:
    """The pre-copy's grid: half the device's SMs, at most ``MAX_BLOCKS``, so the copy beside a
    layer's compute takes no larger share of a smaller GPU than of the one it was measured on."""
    return max(1, min(MAX_BLOCKS, core_count // 2))


LOG_EVERY_S = 30.0
_LOG = {"next": 0.0}


class Precopy:
    """Pre-copy into one layer (the target), launched by the layer before it (``launch``). Every
    buffer is made here, outside any capture (a tensor made in a capture re-runs its init with
    every replay)."""

    def __init__(
        self,
        method,
        weight: torch.Tensor,
        top_k: int,
        stream,
        margin: float = MARGIN,
        max_copies: int = MAX_COPIES,
        blocks: Optional[int] = None,
    ):
        executor = method.device_executor
        r = executor.residency
        k, e = r.slot_expert.numel(), r.expert_slot.numel()
        device = r.step.device
        i32 = dict(dtype=torch.int32, device=device)
        self.method = method
        self.residency = r
        self.store = executor.store
        self.weight = weight  # the target's router [E, H]
        self.top_k = top_k
        self.stream = stream
        if blocks is None:
            blocks = copy_blocks(get_device_core_count(device.index or 0))
        self.margin, self.blocks = margin, blocks
        self.max_copies = min(max_copies, max(0, k - top_k))
        self._xpu = device.type == "xpu"
        if self._xpu:
            self.max_copies = min(1, self.max_copies)
            self.slot_ids = torch.arange(k, **i32)
        # The plan reads bf16 logits; a router in another 16-bit type (fp16 GPTQ models) writes its
        # GEMV into ``router_out`` and is converted.
        self.logits = torch.zeros((1, e), dtype=torch.bfloat16, device=device)
        self.router_out = (
            self.logits
            if weight.dtype == torch.bfloat16
            else torch.zeros((1, e), dtype=weight.dtype, device=device)
        )
        self.src = torch.zeros(k, **i32)
        self.dst = torch.zeros(k, **i32)
        self.count = torch.zeros(1, **i32)
        self.last = torch.full((k,), -1, **i32)
        self.last_stamp = torch.zeros(1, **i32)
        self.counts = torch.zeros(4, **i32)
        # Inputs a captured side stream reads: kept as long as the graphs (the caching allocator
        # tracks a block's uses on its own stream only).
        self.keep: List[torch.Tensor] = []
        self.side_sleep = (
            0  # tests: GPU cycles the side stream spins between plan and copy
        )

    def launch(self, hidden_states: torch.Tensor) -> None:
        """After the predicting layer's gather, prepare the next layer's copy, which
        the target waits for in ``join``."""
        r = self.residency
        dev = torch.get_device_module(self.weight.device)
        main = dev.current_stream()
        if self._xpu:
            # Keep the router GEMV and tensor planning on the capture stream. Moving
            # them onto the copy stream can stall full-model XPU graph replay.
            self._predict(hidden_states)
            self._plan_xpu()
        self.stream.wait_stream(main)
        with device_stream_context(self.stream):
            if not self._xpu:
                from sglang.kernels.ops.moe.paged_experts import (
                    paged_experts_precopy_plan,
                )

                self._predict(hidden_states)
                paged_experts_precopy_plan(
                    self.logits[0],
                    self.top_k,
                    self.margin,
                    self.max_copies,
                    r.step,
                    r.slot_expert,
                    r.expert_slot,
                    r.slot_lastuse,
                    self.src,
                    self.dst,
                    self.count,
                    self.last,
                    self.last_stamp,
                    self.counts,
                )
            if self.side_sleep:
                dev._sleep(self.side_sleep)
            self.store.gather(
                src=self.src, dst=self.dst, count=self.count, blocks=self.blocks
            )
            done = dev.Event()
            done.record(self.stream)
        if not self._xpu:
            if is_device_stream_capturing(self.weight.device):
                self.keep.append(hidden_states)
            else:
                hidden_states.record_stream(self.stream)
        r.precopy_join = done

    def _predict(self, hidden_states: torch.Tensor) -> None:
        x = hidden_states[:1].to(self.weight.dtype)
        torch.mm(x, self.weight.t(), out=self.router_out)
        if self.router_out is not self.logits:
            self.logits.copy_(self.router_out)

    def _plan_xpu(self) -> None:
        """Put the best predicted miss in the oldest unprotected slot."""
        if not self.max_copies:
            return
        r = self.residency
        previous = self.last[:1]
        previous_slot = r.expert_slot.index_select(0, previous.clamp_min(0).long())
        previous_age = r.slot_lastuse.index_select(0, previous_slot.clamp_min(0).long())
        used = (previous >= 0) & (previous_slot >= 0) & (previous_age > self.last_stamp)
        self.counts[1:2].add_(used)
        self.counts[2:3].add_((previous >= 0) & ~used)

        values, predicted = self.logits[0].float().softmax(dim=0).topk(self.top_k + 1)
        predicted = predicted[: self.top_k]
        predicted_slots = r.expert_slot.index_select(0, predicted)
        eligible = (predicted_slots < 0) & (values[:-1] - values[-1] > self.margin)
        rank = eligible.to(torch.int32).argmax(dim=0, keepdim=True)
        copy = eligible.any().view(1)
        expert = predicted.index_select(0, rank)

        protected = (self.slot_ids[:, None] == predicted_slots[None, :]).any(dim=1)
        oldest = r.slot_lastuse.masked_fill(protected, torch.iinfo(torch.int32).max)
        slot = oldest.argmin(dim=0, keepdim=True)
        evicted = r.slot_expert.index_select(0, slot)
        evicted_index = evicted.clamp_min(0).long()
        r.expert_slot.scatter_(
            0,
            evicted_index,
            torch.where(copy & (evicted >= 0), -1, r.expert_slot[evicted_index]),
        )
        r.expert_slot.scatter_(
            0, expert, torch.where(copy, slot.int(), r.expert_slot[expert])
        )
        r.slot_expert.scatter_(0, slot, torch.where(copy, expert.int(), evicted))
        r.slot_lastuse.scatter_(
            0, slot, torch.where(copy, r.step, r.slot_lastuse[slot])
        )
        self.src[:1].copy_(expert)
        self.dst[:1].copy_(slot)
        self.count.copy_(copy)
        self.last[:1].copy_(torch.where(copy, expert, -1))
        self.last_stamp.copy_(r.step)
        self.counts[:1].add_(self.count)
        self.counts[3:4].add_(torch.where(copy, rank, self.top_k))


def join(residency) -> None:
    """Before a layer routes: wait for the copies a pre-copy started into it."""
    done = getattr(residency, "precopy_join", None)
    if done is not None:
        residency.precopy_join = None
        torch.get_device_module(residency.step.device).current_stream().wait_event(done)


# The pre-copies of the installed model, for the counters.
precopies: List[Precopy] = []


def counts() -> dict:
    """Pre-copy counters summed over the layers (a host sync): planned, used, wasted (of the plans
    tallied so far: a plan is tallied at the next one into its layer), skipped (predicted experts
    below the margin or already in a slot)."""
    if not precopies:
        return {}
    total = torch.stack([p.counts for p in precopies]).sum(0).tolist()
    return dict(zip(("planned", "used", "wasted", "skipped"), total))


def maybe_log() -> None:
    """From an eager step (prefill), at most every ``LOG_EVERY_S`` seconds: log the counters
    (debug level)."""
    if not precopies or is_device_stream_capturing(precopies[0].weight.device):
        return
    now = time.monotonic()
    if now < _LOG["next"]:
        return
    _LOG["next"] = now + LOG_EVERY_S
    logger.debug("Paged experts: pre-copy %s", counts())


def _routing_ok(moe) -> Optional[str]:
    """Why the plan kernel cannot reproduce this layer's routing, or None."""
    tk = getattr(getattr(moe, "topk", None), "topk_config", None)
    if tk is None:
        return "no TopK config"
    if tk.scoring_func != "softmax":
        return f"scoring {tk.scoring_func!r}"
    if tk.use_grouped_topk or tk.custom_routing_function is not None:
        return "grouped or custom routing"
    if getattr(tk, "correction_bias", None) is not None:
        return "a correction bias"
    return None


def _copies_ahead(store) -> bool:
    """Whether pre-copy may call this store's ``gather`` beside compute: the host store's own
    copy (each planned expert from the pinned store into its slot, nothing else). A store that
    replaces ``gather``, e.g. one that also plans reads of its own, is skipped until it supports
    being copied into ahead."""
    from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

    return type(store).gather is HostExpertStore.gather


def install(model) -> int:
    """Before the decode graphs are captured (the executors are final): link each paged MoE layer
    with a device executor to the next one whose routing the plan can predict; return how many
    pre-copies there are."""
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    layers = getattr(getattr(model, "model", None), "layers", None) or []
    moes = []
    for layer in layers:
        m = getattr(layer, "mlp", None)
        method = getattr(getattr(m, "experts", None), "quant_method", None)
        if (
            isinstance(method, PagedExpertsMoEMethod)
            and method.device_executor is not None
            and hasattr(getattr(m, "gate", None), "weight")
        ):
            moes.append((m, method))
    if moes and any(m.device_executor.precopy_next is not None for _, m in moes):
        return len(
            precopies
        )  # linked by an earlier capture (recapture keeps the links)
    del precopies[:]
    if len(moes) < 2:
        return 0
    stream = None
    skipped = {}
    for (_, method), (nxt, nxt_method) in zip(moes, moes[1:]):
        why = _routing_ok(nxt)
        if why is None and not _copies_ahead(nxt_method.device_executor.store):
            why = "a store that plans its own copies"
        weight = nxt.gate.weight
        experts = nxt_method.device_executor.residency.expert_slot.numel()
        # Each layer's own routing width (some models set it per layer).
        top_k = int(nxt.topk.topk_config.top_k or 0) if why is None else 0
        if why is None and weight.dtype not in (torch.bfloat16, torch.float16):
            why = f"a {weight.dtype} router"
        if why is None and weight.shape[0] != experts:
            why = "a router width other than the expert count (redundant experts)"
        if why is None and experts > 1024:
            why = f"{experts} experts (at most 1024)"
        if why is None and not 1 <= top_k <= min(32, experts - 1):
            why = f"top-{top_k} routing (1 to 32)"
        if why is None and nxt_method.num_resident <= top_k:
            why = "no slot beyond the routed ones"
        if why is not None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        if stream is None:
            stream = create_device_stream(weight.device)
        pre = Precopy(nxt_method, weight.data, top_k, stream)
        method.device_executor.precopy_next = pre
        precopies.append(pre)
    if skipped:
        logger.info(
            "Paged experts: no pre-copy into %s",
            ", ".join(f"{n} layer(s) with {why}" for why, n in skipped.items()),
        )
    if not precopies:
        return 0
    # cuBLAS sets up its workspace for a stream on the first GEMM there: do it before any capture.
    with device_stream_context(stream):
        p = precopies[0]
        x = torch.zeros(
            (1, p.weight.shape[1]), dtype=p.weight.dtype, device=p.weight.device
        )
        torch.mm(x, p.weight.t(), out=p.router_out)
    stream.synchronize()
    logger.info(
        "Paged experts: pre-copy of predicted experts into %d of %d MoE layers",
        len(precopies),
        len(moes),
    )
    return len(precopies)


class DiskReadAhead:
    """One predicted expert for the next eager XPU MoE layer. A read lives in private
    staging until the true router asks for it, so speculation cannot displace a host row.
    """

    def __init__(self):
        self.worker = ThreadPoolExecutor(2, thread_name_prefix="expert-read-ahead")
        self.stream = None
        self.pending = {}
        self.abandoned = []
        self.buffers = {}
        self.buffer_lock = Lock()
        self.recent = deque(maxlen=32)
        self.attempts = 0
        self.completed = 0
        self.used = 0
        self.lead_ns = 0

    def launch(self, hidden_states, *, store, weight, policy, top_k=1) -> None:
        if hidden_states.shape[0] != 1:
            return
        self._reap_abandoned()
        # The current layer still owns its prediction while the next one starts.
        if store in self.pending or len(self.pending) + len(self.abandoned) >= 2:
            return
        self.attempts += 1
        # Sample occasionally when fewer than a quarter of the recent reads were useful.
        if (
            len(self.recent) == self.recent.maxlen
            and 4 * sum(self.recent) < len(self.recent)
            and self.attempts % 8
        ):
            return

        if self.stream is None:
            self.stream = create_device_stream(weight.device)
        self.stream.wait_stream(torch.xpu.current_stream(weight.device))
        predicted = torch.empty(top_k, device="cpu", dtype=torch.int64, pin_memory=True)
        ready = torch.xpu.Event()
        with device_stream_context(self.stream):
            logits = torch.mm(hidden_states.to(weight.dtype), weight.t())
            predicted.copy_(logits[0].topk(top_k).indices, non_blocking=True)
            ready.record(self.stream)
        hidden_states.record_stream(self.stream)
        available = store.in_host_rows() | policy.resident.keys()
        self.pending[store] = self.worker.submit(
            self._read, store.reader, ready, predicted, available
        )

    def _read(self, reader, ready, predicted, available):
        ready.synchronize()
        expert = next((e for e in predicted.tolist() if e not in available), None)
        if expert is None:
            return None
        size = reader.layout.object_bytes
        with self.buffer_lock:
            free = self.buffers.setdefault(size, [])
            buffer = free.pop() if free else None
        if buffer is None:
            buffer = mmap.mmap(-1, size)
        try:
            reader.read_object(expert, buffer)
        except BaseException:
            self._release(buffer)
            raise
        return expert, buffer, time.perf_counter_ns()

    def _release(self, buffer):
        with self.buffer_lock:
            self.buffers[len(buffer)].append(buffer)

    @staticmethod
    def _finish(pending):
        try:
            return pending.result()
        except OSError:
            logger.debug("Paged experts: speculative SSD read failed", exc_info=True)
            return None

    def _reap_abandoned(self):
        active = []
        for pending in self.abandoned:
            if pending.done():
                result = self._finish(pending)
                if result is not None:
                    self._release(result[1])
                    self._record(False)
            else:
                active.append(pending)
        self.abandoned = active

    def consume(self, store, reads):
        pending = self.pending.pop(store, None)
        if pending is None:
            return reads
        if not pending.done():
            # The real route can start its reads even if speculation is late.
            # Keep outstanding work in the limit until its buffer can be retired.
            self.abandoned.append(pending)
            return reads
        staged = self._finish(pending)
        if staged is None:
            return reads
        expert, buffer, ready_at = staged
        queued_for_ns = time.perf_counter_ns() - ready_at
        try:
            for index, (requested, dests) in enumerate(reads):
                if requested == expert:
                    store.reader.copy_object(buffer, dests)
                    self.lead_ns += queued_for_ns
                    self._record(True)
                    return reads[:index] + reads[index + 1 :]
        finally:
            self._release(buffer)
        self._record(False)
        return reads

    def _record(self, used: bool) -> None:
        self.recent.append(used)
        self.completed += 1
        self.used += used
        if self.completed % self.recent.maxlen == 0:
            logger.debug(
                "Paged experts: SSD read-ahead used %d of %d completed predictions "
                "(mean lead %.2f ms for used reads)",
                self.used,
                self.completed,
                self.lead_ns / (1e6 * max(self.used, 1)),
            )


def install_xpu_disk_read_ahead(model) -> int:
    from sglang.srt.layers.moe.paged_experts.disk_tier import TieredExpertStore
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    layers = getattr(getattr(model, "model", None), "layers", None) or []
    read_ahead = DiskReadAhead()
    linked = 0
    for layer, next_layer in zip(layers, layers[1:]):
        moe, target = getattr(layer, "mlp", None), getattr(next_layer, "mlp", None)
        source_method = getattr(getattr(moe, "experts", None), "quant_method", None)
        target_method = getattr(getattr(target, "experts", None), "quant_method", None)
        if not (
            isinstance(source_method, PagedExpertsMoEMethod)
            and isinstance(target_method, PagedExpertsMoEMethod)
            and not source_method.graphs
            and not target_method.graphs
            and isinstance(target_method.store, TieredExpertStore)
            and _routing_ok(target) is None
        ):
            continue
        weight = getattr(getattr(target, "gate", None), "weight", None)
        if weight is None or weight.shape[0] != target_method.num_experts:
            continue
        target_method.store.read_ahead = read_ahead
        source_method.executor.precopy_next = partial(
            read_ahead.launch,
            store=target_method.store,
            weight=weight.data,
            policy=target_method.policy,
            top_k=target.topk.topk_config.top_k,
        )
        linked += 1
    logger.info("Paged experts: SSD read-ahead into %d eager XPU MoE layers", linked)
    return linked
