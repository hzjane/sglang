"""Single-XPU paging of online and block-quantized FP8 experts."""

import sys
from dataclasses import replace

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

if is_xpu():
    from sgl_kernel.utils import is_xe2_arch

    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    from sglang.srt.server_args import ServerArgs


def _runner_backend():
    if not is_xpu():
        return None
    if getattr(torch.xpu.get_device_properties(), "is_integrated_gpu", False):
        return "triton"
    try:
        return "auto" if is_xe2_arch() else None
    except RuntimeError as exc:
        if "Unsupported XPU architecture" not in str(exc):
            raise
        return None


MOE_RUNNER_BACKEND = _runner_backend()
pytestmark = pytest.mark.skipif(
    MOE_RUNNER_BACKEND is None, reason="Requires an XPU with an FP8 MoE runner"
)


@pytest.fixture(params=[False, True], ids=["online", "block"])
def block_fp8(request):
    return request.param


def _load_layer(weights, block_fp8, *, paged, graph=False, no_combine=False):
    args = ServerArgs(
        model_path="dummy",
        device="xpu",
        moe_runner_backend=MOE_RUNNER_BACKEND,
        enable_paged_experts=paged,
        paged_experts_num_resident=8,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED),
            decode=PhaseConfig(backend=Backend.FULL if graph else Backend.DISABLED),
        ),
    )
    publish(args, role="test", ranks=SpawnRanks(world_rank=0))
    initialize_moe_config()
    with torch.device("xpu"):
        layer = FusedMoE(
            num_experts=16,
            hidden_size=256,
            intermediate_size=128,
            layer_id=0,
            top_k=4,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=block_fp8,
                weight_block_size=[128, 128] if block_fp8 else None,
            ),
            uses_expert_location=False,
        )
    for name, shard, rows in weights:
        param = getattr(layer, name)
        for expert, row in enumerate(rows):
            param.weight_loader(param, row, name, shard, expert_id=expert)
    layer.quant_method.process_weights_after_loading(layer)
    if no_combine:
        layer.quant_method.create_moe_runner(
            layer,
            replace(
                layer.quant_method.moe_runner_config,
                inplace=False,
                no_combine=True,
                no_combine_keep_router_weight=True,
            ),
        )
    return layer


def _checkpoint_weights(rng, block_fp8):
    weights = []
    for name, shard, shape in (
        ("w13_weight", "w1", (128, 256)),
        ("w13_weight", "w3", (128, 256)),
        ("w2_weight", "w2", (256, 128)),
    ):
        rows = torch.randn((16, *shape), generator=rng, dtype=torch.bfloat16)
        if block_fp8:
            rows = (rows * 32).to(torch.float8_e4m3fn)
            blocks = tuple(dim // 128 for dim in shape)
            scales = torch.rand((16, *blocks), generator=rng) * 0.002 + 0.0005
            weights.append((f"{name}_scale_inv", shard, scales))
        else:
            rows = rows * 0.05
        weights.append((name, shard, rows))
    return weights


def _dispatch(ids, rng):
    x = torch.randn((len(ids), 256), generator=rng, dtype=torch.bfloat16).to("xpu")
    topk = StandardTopKOutput(
        topk_ids=torch.tensor(ids, dtype=torch.int32, device="xpu"),
        topk_weights=torch.tensor(
            [0.4, 0.3, 0.2, 0.1], dtype=torch.float32, device="xpu"
        ).repeat(len(ids), 1),
        router_logits=None,
    )
    return StandardDispatchOutput(x, None, topk)


def _reference_output(layer, dispatch):
    method = layer.quant_method
    # The baseline can write into its input in place.
    output = method.apply(
        layer, dispatch._replace(hidden_states=dispatch.hidden_states.clone())
    ).hidden_states
    if method.moe_runner_config.no_combine:
        output = output.sum(dim=1, dtype=torch.float32).to(torch.bfloat16)
    return output


@torch.inference_mode()
def test_fp8_multiple_waves(block_fp8):
    rng = torch.Generator().manual_seed(8)
    weights = _checkpoint_weights(rng, block_fp8)
    reset_context()
    try:
        # Match the per-entry BF16 rounding before the block-FP8 top-k sum.
        reference = _load_layer(weights, block_fp8, paged=False, no_combine=block_fp8)
        paged = _load_layer(weights, block_fp8, paged=True)
        assert paged.w13_weight.shape[0] == paged.w2_weight.shape[0] == 8
        assert paged.w13_weight.dtype == torch.float8_e4m3fn
        assert paged.w2_weight.dtype == torch.float8_e4m3fn
        host = paged.quant_method.store.host
        scale = "weight_scale_inv" if block_fp8 else "weight_scale"
        assert set(host) == {
            "w13_weight",
            "w2_weight",
            f"w13_{scale}",
            f"w2_{scale}",
        }
        for name, rows in host.items():
            assert rows.is_pinned()
            torch.testing.assert_close(
                rows.view(torch.uint8),
                getattr(reference, name).detach().cpu().view(torch.uint8),
                rtol=0,
                atol=0,
            )

        # One wave with a miss, several waves with more than eight distinct experts,
        # then revisit the first route after eviction.
        first = [[0, 3, 6, 10], [1, 3, -1, 10]]
        for ids in (first, [[2, 9, 12, 15], [0, 3, 11, 14], [6, 4, -1, 13]], first):
            dispatch = _dispatch(ids, rng)
            expected = _reference_output(reference, dispatch)
            actual = paged.quant_method.apply(paged, dispatch).hidden_states
            # Top-1 outputs round to BF16 before the framework's FP32 reduction.
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)
    finally:
        reset_context()


@torch.inference_mode()
def test_fp8_decode_graph_replay(block_fp8):
    rng = torch.Generator().manual_seed(16)
    weights = _checkpoint_weights(rng, block_fp8)
    reset_context()
    graph = torch.xpu.XPUGraph()
    try:
        reference = _load_layer(weights, block_fp8, paged=False, no_combine=True)
        paged = _load_layer(weights, block_fp8, paged=True, graph=True)
        method = paged.quant_method
        residency = method.device_executor.residency

        static = _dispatch([[0, 1, 2, 3], [4, 5, 6, 7]], rng)
        stream = torch.xpu.Stream()
        stream.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(stream):
            method.apply(paged, static)
        stream.synchronize()
        with torch.xpu.graph(xpu_graph=graph, stream=stream):
            captured = method.apply(paged, static).hidden_states

        misses = _dispatch([[9, 2, 9, 11], [12, 15, -1, 9]], rng)
        static.hidden_states.copy_(misses.hidden_states)
        static.topk_output.topk_ids.copy_(misses.topk_output.topk_ids)
        for expected_copies in (4, 0):
            graph.replay()
            torch.xpu.synchronize()
            assert residency.count.item() == expected_copies
            expected = _reference_output(reference, misses)
            torch.testing.assert_close(captured, expected, atol=5e-4, rtol=0.01)

        # A larger step uses host-planned waves, grows the eager workspace, and
        # hands the new residency back to the next replay.
        prefill = _dispatch([[2, 3, 4, 5], [6, 7, 8, 9], [10, 11, 12, 13]] * 5, rng)
        actual = method.apply(paged, prefill).hidden_states
        expected = _reference_output(reference, prefill)
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)

        for ids in ([[0, 15, 5, 14], [4, 12, -1, 3]], [[-1] * 4] * 2):
            dispatch = _dispatch(ids, rng)
            static.hidden_states.copy_(dispatch.hidden_states)
            static.topk_output.topk_ids.copy_(dispatch.topk_output.topk_ids)
            graph.replay()
            torch.xpu.synchronize()
            expected = _reference_output(reference, dispatch)
            torch.testing.assert_close(captured, expected, atol=5e-4, rtol=0.01)
            slots = residency.slot_expert.cpu().long()
            for name, host in method.store.host.items():
                table = getattr(paged, name).detach().cpu()
                actual_bytes = table.reshape(table.shape[0], -1).view(torch.uint8)
                host_bytes = host.reshape(host.shape[0], -1).view(torch.uint8)
                assert torch.equal(actual_bytes, host_bytes[slots])
    finally:
        torch.xpu.synchronize()
        graph.reset()
        reset_context()


@torch.inference_mode()
def test_fp8_graph_precopy_respects_the_real_route(block_fp8):
    from sglang.srt.layers.moe.paged_experts.precopy import Precopy

    rng = torch.Generator().manual_seed(81)
    weights = _checkpoint_weights(rng, block_fp8)
    reset_context()
    graph = torch.xpu.XPUGraph()
    try:
        reference = _load_layer(weights, block_fp8, paged=False, no_combine=True)
        paged = _load_layer(weights, block_fp8, paged=True, graph=True)
        method = paged.quant_method
        residency = method.device_executor.residency
        static = _dispatch([[0, 1, 2, 3]], rng)
        prediction_input = torch.zeros_like(static.hidden_states)
        router = torch.eye(16, 256, device="xpu", dtype=torch.bfloat16)
        precopy = Precopy(method, router, 4, torch.xpu.Stream())

        def step():
            precopy.launch(prediction_input)
            return method.apply(paged, static).hidden_states

        stream = torch.xpu.Stream()
        stream.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(stream):
            step()
        stream.synchronize()
        with torch.xpu.graph(xpu_graph=graph, stream=stream):
            captured = step()

        for predicted, routed, demand_copies, tallies in (
            (14, 14, 0, [1, 0, 0]),
            (15, 13, 1, [2, 1, 0]),
            (12, 13, 0, [3, 1, 1]),
        ):
            prediction_input.zero_()
            prediction_input[0, :3].fill_(2)
            prediction_input[0, predicted] = 8
            dispatch = _dispatch([[0, 1, 2, routed]], rng)
            static.hidden_states.copy_(dispatch.hidden_states)
            static.topk_output.topk_ids.copy_(dispatch.topk_output.topk_ids)
            graph.replay()
            torch.xpu.synchronize()

            assert precopy.src[0].item() == predicted
            assert residency.count.item() == demand_copies
            assert residency.expert_slot[:3].tolist() == [0, 1, 2]
            assert precopy.counts[:3].tolist() == tallies
            torch.testing.assert_close(
                captured, _reference_output(reference, dispatch), atol=5e-4, rtol=0.01
            )
    finally:
        torch.xpu.synchronize()
        graph.reset()
        reset_context()


@torch.inference_mode()
def test_fp8_graph_gathers_only_ready_prefetch_rows(block_fp8):
    from sglang.kernels.ops.moe.paged_experts_xpu import (
        paged_experts_decide,
        paged_experts_gather,
    )
    from sglang.srt.mem_cache.pool_host.common import make_kernel_ptr_table

    rng = torch.Generator().manual_seed(45)
    reset_context()
    graph = torch.xpu.XPUGraph()
    try:
        layer = _load_layer(
            _checkpoint_weights(rng, block_fp8), block_fp8, paged=True, graph=True
        )
        store = layer.quant_method.store
        r = layer.quant_method.device_executor.residency
        states = (r.step, r.slot_expert, r.expert_slot, r.slot_lastuse)
        initial = tuple(tensor.clone() for tensor in states)
        routes = torch.tensor([12, 14, 8, 9], dtype=torch.int32, device="xpu")
        weights = torch.ones(4, dtype=torch.float32, device="xpu")
        ids, scores = torch.empty_like(routes), torch.empty_like(weights)
        ready = torch.full((3,), -1, dtype=torch.int32, device="xpu")
        hit_count = torch.zeros(1, dtype=torch.int32, device="xpu")
        scratch = tuple(
            rows.reshape(rows.shape[0], -1)
            .view(torch.uint8)[[12, 14, 8]]
            .view(rows.dtype)
            .reshape(3, *rows.shape[1:])
            .to("xpu")
            for rows in store.host.values()
        )
        pointers = make_kernel_ptr_table(
            scratch, torch.device("xpu", 0), host_memory_registered=False
        )

        def step():
            for tensor, saved in zip(states, initial):
                tensor.copy_(saved)
            hit_count.zero_()
            paged_experts_decide(
                routes,
                weights,
                r.step,
                r.slot_expert,
                r.expert_slot,
                r.slot_lastuse,
                r.src,
                r.dst,
                r.count,
                ids,
                scores,
                ready_expert=ready,
                prefetch_hits=hit_count,
            )
            paged_experts_gather(
                *store._gather_args, r.src, r.dst, r.count, blocks=256, scratch=pointers
            )

        stream = torch.xpu.Stream()
        stream.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(stream):
            step()
        stream.synchronize()
        with torch.xpu.graph(xpu_graph=graph, stream=stream):
            step()

        for candidates, expected, hits in (
            ([12, 14, 8], [-1, -2, -3, 9], 3),
            ([12, 14, -1], [-1, -2, 8, 9], 2),
            ([-1, 14, -1], [12, -2, 8, 9], 1),
            ([3, 4, 5], [12, 14, 8, 9], 0),
            ([-1, -1, -1], [12, 14, 8, 9], 0),
        ):
            ready.copy_(torch.tensor(candidates, dtype=torch.int32))
            graph.replay()
            torch.xpu.synchronize()
            assert r.src[:4].tolist() == expected
            assert hit_count.item() == hits
            for name, rows in store.host.items():
                table = getattr(layer, name)
                values = (
                    table.reshape(table.shape[0], -1)
                    .view(torch.uint8)[ids.long()]
                    .cpu()
                )
                wanted = rows.reshape(rows.shape[0], -1).view(torch.uint8)[
                    routes.cpu().long()
                ]
                assert torch.equal(values, wanted)
    finally:
        torch.xpu.synchronize()
        graph.reset()
        reset_context()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
