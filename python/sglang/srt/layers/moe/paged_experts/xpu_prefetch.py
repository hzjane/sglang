"""Nonblocking RAM-to-VRAM expert prefetch for single-token Full XPUGraph."""

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path

import torch

from sglang.kernels.ops.moe.paged_experts_xpu import paged_experts_gather
from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.precopy import _copies_ahead, _routing_ok
from sglang.srt.mem_cache.pool_host.common import make_kernel_ptr_table

logger = logging.getLogger(__name__)

MAX_COPIES = 3
MAX_EXPERTS = 1023


def _build_library() -> Path:
    compiler = shutil.which("icpx")
    if compiler is None:
        raise RuntimeError("XPU expert prefetch requires the oneAPI compiler (icpx)")
    source = (
        Path(__file__).resolve().parents[3]
        / "hardware_backend/xpu/paged_experts_prefetch.cpp"
    )
    compiler_path = Path(compiler).resolve()
    build_key = (
        f"{compiler_path}:{compiler_path.stat().st_mtime_ns}:{torch.__version__}"
    ).encode()
    digest = hashlib.sha256(source.read_bytes() + build_key).hexdigest()[:16]
    cache = Path(envs.SGLANG_CACHE_DIR.get()).expanduser() / "xpu_paged_experts"
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"prefetch-{digest}.so"
    if not library.is_file():
        # Publish only a complete binary. Two simultaneous server starts can
        # build independently without using each other's partial output.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            built = Path(tmp) / library.name
            subprocess.run(
                [
                    compiler,
                    "-fsycl",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-pthread",
                    str(source),
                    "-lze_loader",
                    "-o",
                    str(built),
                ],
                check=True,
            )
            built.replace(library)
    return library


class _Target:
    def __init__(self, owner, index, moe, method):
        self.owner = owner
        self.index = index
        self.store = method.store
        self.residency = method.device_executor.residency
        self.weight = moe.gate.weight.data
        self.num_experts = self.weight.shape[0]
        self.top_k = moe.topk.topk_config.top_k
        self.infinity_bits = 0x7F80 if self.weight.dtype == torch.bfloat16 else 0x7C00
        device = self.weight.device
        self.logits = self.weight.new_empty((1, self.num_experts))
        self.ready = torch.full((MAX_COPIES,), -1, device=device, dtype=torch.int32)
        self.hits = owner.hits[index : index + 1] if owner.hits is not None else None
        host = [row for row in self.store.host.values() if row[0].numel()]
        self.scratch = tuple(
            torch.empty_like(row[:MAX_COPIES], device=device) for row in host
        )
        self.pointers = make_kernel_ptr_table(
            self.scratch, device, host_memory_registered=False
        )
        owner.bind(self, host)

    def predict(self, hidden):
        torch.mm(hidden[:1].to(self.weight.dtype), self.weight.t(), out=self.logits)

    def gather(self):
        r = self.residency
        paged_experts_gather(
            *self.store._gather_args,
            r.src,
            r.dst,
            r.count,
            blocks=256,
            scratch=self.pointers,
        )


class _Prefetch:
    def __init__(self, count, device):
        lib = ctypes.CDLL(str(_build_library()))
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        for name, args, result in (
            ("error", [], ctypes.c_char_p),
            ("create", [ptr, ctypes.c_size_t], ptr),
            (
                "bind",
                [ptr, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_size_t, ptr, ptr, ptr],
                integer,
            ),
            ("start", [ptr], integer),
            ("stats", [ptr, ptr, ptr, ptr], None),
            ("destroy", [ptr], None),
            (
                "stage",
                [
                    ptr,
                    ptr,
                    integer,
                    integer,
                    ptr,
                    ptr,
                    ptr,
                    ptr,
                    integer,
                    integer,
                    integer,
                    ctypes.c_bool,
                ],
                integer,
            ),
        ):
            fn = getattr(lib, f"expert_prefetch_{name}")
            fn.argtypes, fn.restype = args, result
            setattr(self, f"_{name}", fn)
        self.device = device
        self.targets = []
        self.epoch = torch.zeros(1, device=device, dtype=torch.int64)
        self.hits = (
            torch.zeros(count, device=device, dtype=torch.int32)
            if logger.isEnabledFor(logging.DEBUG)
            else None
        )
        self.handle = self._create(torch.xpu.current_stream(device).sycl_queue, count)
        if not self.handle:
            raise RuntimeError(self.error())
        self._cleanup = None

    def error(self):
        return self._error().decode("utf-8", errors="replace")

    def bind(self, target, host):
        fields = len(host)
        pointers = ctypes.c_void_p * fields
        host_ptr = pointers(*(row.data_ptr() for row in host))
        scratch_ptr = pointers(*(row.data_ptr() for row in target.scratch))
        sizes = (ctypes.c_size_t * fields)(*(row[0].nbytes for row in host))
        if self._bind(
            self.handle,
            target.index,
            target.num_experts,
            fields,
            host_ptr,
            scratch_ptr,
            sizes,
        ):
            raise RuntimeError(self.error())

    def start(self):
        # Drop the mailbox only after captured consumers have retired. Keep
        # the pinned store and staging rows alive until the worker has drained.
        buffers = tuple(
            row
            for target in self.targets
            for row in (*target.scratch, *target.store.host.values())
        )
        self._cleanup = weakref.finalize(
            self,
            self._retire,
            torch.xpu.synchronize,
            self.device,
            self._destroy,
            self.handle,
            buffers,
        )
        if self._start(self.handle):
            raise RuntimeError(self.error())
        self.stage(None, None)
        torch.xpu.current_stream(self.device).synchronize()

    @staticmethod
    def _retire(synchronize, device, destroy, handle, buffers):
        try:
            synchronize(device)
        finally:
            destroy(handle)

    def stage(self, incoming, outgoing):
        if self._stage(
            torch.xpu.current_stream(self.device).sycl_queue,
            self.handle,
            incoming.index if incoming is not None else -1,
            outgoing.index if outgoing is not None else -1,
            self.epoch.data_ptr(),
            incoming.ready.data_ptr() if incoming is not None else None,
            outgoing.logits.data_ptr() if outgoing is not None else None,
            outgoing.residency.expert_slot.data_ptr() if outgoing is not None else None,
            outgoing.top_k if outgoing is not None else 0,
            outgoing.num_experts if outgoing is not None else 0,
            outgoing.infinity_bits if outgoing is not None else 0,
            outgoing is not None and outgoing.index == 0,
        ):
            raise RuntimeError(self.error())

    def log_stats(self):
        if self.hits is None:
            return
        submitted, completed = ctypes.c_uint64(), ctypes.c_uint64()
        status = ctypes.c_int()
        self._stats(
            self.handle,
            ctypes.byref(submitted),
            ctypes.byref(completed),
            ctypes.byref(status),
        )
        logger.debug(
            "XPU expert prefetch: %d requests submitted, %d complete, %d rows adopted, DMA status %d",
            submitted.value,
            completed.value,
            self.hits.sum().item(),
            status.value,
        )


def install(model) -> None:
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    if getattr(model, "xpu_expert_prefetch", None) is not None:
        return
    layers = getattr(getattr(model, "model", None), "layers", ())
    links = []
    for source_layer, target_layer in zip(layers, layers[1:]):
        source_moe = getattr(source_layer, "mlp", None)
        target_moe = getattr(target_layer, "mlp", None)
        source = getattr(getattr(source_moe, "experts", None), "quant_method", None)
        target = getattr(getattr(target_moe, "experts", None), "quant_method", None)
        weight = getattr(getattr(target_moe, "gate", None), "weight", None)
        if (
            isinstance(source, PagedExpertsMoEMethod)
            and isinstance(target, PagedExpertsMoEMethod)
            and source.device_executor is not None
            and target.device_executor is not None
            and _copies_ahead(target.store)
            and weight is not None
            and weight.dtype in (torch.bfloat16, torch.float16)
            and weight.shape == (target.num_experts, source.hidden_size)
            and MAX_COPIES <= target.num_experts <= MAX_EXPERTS
            and _routing_ok(target_moe) is None
            and 0 < (target_moe.topk.topk_config.top_k or 0) <= target.num_experts
        ):
            links.append((source.device_executor, target_moe, target))
    if not links:
        return

    device = links[0][1].gate.weight.device
    if getattr(torch.xpu.get_device_properties(device), "is_integrated_gpu", False):
        return
    if (
        os.environ.get("UR_L0_USE_COPY_ENGINE") != "0"
        or os.environ.get("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD") != "1"
    ):
        logger.warning(
            "XPU expert prefetch requires a dedicated copy queue. Set "
            "UR_L0_USE_COPY_ENGINE=0 and UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 "
            "before starting the server."
        )
        return
    owner = _Prefetch(len(links), device)
    try:
        for index, (_, moe, method) in enumerate(links):
            owner.targets.append(_Target(owner, index, moe, method))
        owner.start()
    except BaseException:
        if owner._cleanup is None:
            owner._destroy(owner.handle)
        else:
            owner._cleanup()
        raise

    for (executor, _, method), target in zip(links, owner.targets):
        executor.xpu_prefetch_out = target
        method.device_executor.xpu_prefetch_in = target
    model.xpu_expert_prefetch = owner
    logger.info("XPU expert prefetch linked %d layers", len(links))
