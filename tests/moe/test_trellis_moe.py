from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("cutlass")

from sparkinfer.moe import trellis_moe
from sparkinfer.moe.trellis_moe import _impl as trellis_impl
from sparkinfer.moe._shared.kernels.w4a16.host import plan_w4a16_buffers


_MCG = np.uint64(0xCBAC1FED)
_MASK = np.uint32(0x8FFF8FFF)
_ORC = np.uint32(0x3B603B60)


def _caps(**overrides) -> trellis_moe.Caps:
    values = {
        "max_tokens": 32,
        "num_topk": 8,
        "num_experts": 192,
        "hidden_size": 6144,
        "intermediate_size": 512,
        "route_num_experts": 256,
        "block_size_m": 8,
        "input_dtype": torch.bfloat16,
        "device": "cuda:0",
    }
    values.update(overrides)
    return trellis_moe.Caps(**values)


def test_caps_preserve_exact_block_m_and_input_dtypes() -> None:
    bf16 = _caps(block_size_m=8, input_dtype=torch.bfloat16)
    fp16 = _caps(block_size_m=64, input_dtype=torch.float16)

    assert bf16.block_size_m == 8
    assert bf16.route_num_experts == 256
    assert bf16.input_dtype == torch.bfloat16
    assert fp16.block_size_m == 64
    assert fp16.input_dtype == torch.float16


def test_adapter_caps_are_opt_in_and_require_bf16() -> None:
    assert not _caps().adapter_aware
    assert _caps(adapter_aware=True).adapter_aware
    assert all(
        callable(getattr(trellis_moe, name))
        for name in ("run_fc1", "activation_output", "run_fc2", "run_sum")
    )
    with pytest.raises(TypeError, match="requires BF16"):
        _caps(adapter_aware=True, input_dtype=torch.float16)


@pytest.mark.parametrize("block_size_m", [0, 4, 12, 128])
def test_caps_reject_unsupported_block_m(block_size_m: int) -> None:
    with pytest.raises(ValueError, match="block_size_m"):
        _caps(block_size_m=block_size_m)


def test_low_level_buffer_plan_honors_explicit_block_m() -> None:
    prepared = SimpleNamespace(
        num_experts=256,
        hidden_size=6144,
        intermediate_size=512,
        is_gated=True,
    )
    automatic = plan_w4a16_buffers(
        prepared,
        m=1024,
        topk=8,
        route_num_experts=256,
        sms=120,
    )
    exact = plan_w4a16_buffers(
        prepared,
        m=1024,
        topk=8,
        route_num_experts=256,
        sms=120,
        full_rotation=True,
        block_size_m=8,
    )

    assert automatic.block_size_m != 8
    assert exact.block_size_m == 8
    assert exact.rotation_a_elements == 1024 * 8 * 6144
    with pytest.raises(ValueError, match="block_size_m"):
        plan_w4a16_buffers(
            prepared,
            m=1,
            topk=8,
            route_num_experts=256,
            sms=120,
            block_size_m=4,
        )


def _cpu_weight_tensors() -> tuple[torch.Tensor, ...]:
    w13 = torch.zeros((2, 1, 8, 8, 48), dtype=torch.int16)
    w2 = torch.zeros((1, 8, 8, 48), dtype=torch.int16)
    edge = torch.ones((1, 128), dtype=torch.float16)
    intermediate = torch.ones((1, 384), dtype=torch.float16)
    return w13, w2, edge, edge.clone(), intermediate, edge.clone()


def test_prepare_weights_rejects_non_mcg_before_cuda_work() -> None:
    w13, w2, gate_suh, up_suh, intermediate, down_svh = _cpu_weight_tensors()
    with pytest.raises(NotImplementedError, match="only the MCG"):
        trellis_moe.prepare_weights(
            w13,
            w2,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=intermediate,
            down_svh=down_svh,
            codebook="mul1",
            tile_config=(64, 128, 64, 128),
        )
    with pytest.raises(ValueError, match="unexpected MCG marker"):
        trellis_moe.prepare_weights(
            w13,
            w2,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=intermediate,
            down_svh=down_svh,
            mcg=0x83DCD12D,
            tile_config=(64, 128, 64, 128),
        )


def test_prepare_weights_validates_all_rotation_shapes() -> None:
    w13, w2, gate_suh, up_suh, intermediate, down_svh = _cpu_weight_tensors()
    with pytest.raises(ValueError, match="intermediate_rotations must have shape"):
        trellis_moe.prepare_weights(
            w13,
            w2,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=intermediate[:, :-1].contiguous(),
            down_svh=down_svh,
            tile_config=(64, 128, 64, 128),
        )


def _decode_3inst_fp16(window: np.ndarray) -> np.ndarray:
    value = window.astype(np.uint64)
    value = ((value * _MCG) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    value = np.uint32((value & _MASK) ^ _ORC)
    low = (value & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    high = (
        ((value >> np.uint32(16)) & np.uint32(0xFFFF))
        .astype(np.uint16)
        .view(np.float16)
    )
    return (low.astype(np.float16) + high.astype(np.float16)).astype(np.float16)


def _decode_lane(tile_words: np.ndarray, lane: int, bits: int) -> np.ndarray:
    width = 8 * bits
    values = []
    for weight in range(8):
        end_bit = (lane * 8 + weight + 257) * bits
        start_bit = end_bit - 16
        first_word = start_bit // 32
        last_word = (end_bit - 1) // 32
        shift = (last_word + 1) * 32 - end_bit
        first = tile_words[..., first_word % width].astype(np.uint64)
        last = tile_words[..., last_word % width].astype(np.uint64)
        merged = (first << np.uint64(32)) | last
        window = ((merged >> np.uint64(shift)) & np.uint64(0xFFFF)).astype(np.uint32)
        values.append(_decode_3inst_fp16(window))
    return np.stack(values, axis=-1).astype(np.float16)


def _reconstruct_native(trellis: torch.Tensor) -> torch.Tensor:
    native = trellis.detach().cpu().numpy()
    bits = int(native.shape[-1]) // 16
    k_tiles, n_tiles, _ = native.shape
    packed = native.view(np.uint16).reshape(k_tiles, n_tiles, 8 * bits, 2)
    words = packed[..., 0].astype(np.uint32) | (
        packed[..., 1].astype(np.uint32) << np.uint32(16)
    )
    output = np.zeros((k_tiles * 16, n_tiles * 16), dtype=np.float16)
    for k_tile in range(k_tiles):
        for n_tile in range(n_tiles):
            lanes = np.stack(
                [_decode_lane(words[k_tile, n_tile], lane, bits) for lane in range(32)]
            )
            block = np.zeros((16, 16), dtype=np.float16)
            for lane in range(32):
                row0 = (lane % 4) * 2
                rows = (row0, row0 + 1, row0 + 8, row0 + 9)
                col0 = lane // 8
                col1 = col0 + 4
                parity = (lane >> 2) & 1
                for weight in range(8):
                    block[
                        rows[weight % 4], 2 * (col0 if weight < 4 else col1) + parity
                    ] = lanes[lane, weight]
            output[
                k_tile * 16 : (k_tile + 1) * 16,
                n_tile * 16 : (n_tile + 1) * 16,
            ] = block
    return torch.from_numpy(output)


def _hadamard_128(device: torch.device) -> torch.Tensor:
    indices = torch.arange(128, dtype=torch.int64)
    rows = []
    for row in range(128):
        parity = torch.tensor(
            [(row & int(col)).bit_count() & 1 for col in indices],
            dtype=torch.bool,
        )
        rows.append(torch.where(parity, -1.0, 1.0))
    return (torch.stack(rows) / (128.0**0.5)).to(device)


def _had128(
    value: torch.Tensor,
    hadamard: torch.Tensor,
    *,
    suh: torch.Tensor | None = None,
    svh: torch.Tensor | None = None,
    store_fp16: bool,
) -> torch.Tensor:
    work = value.float()
    if suh is not None:
        work = (work * suh.float()).to(torch.float16).float()
    rows, width = work.shape
    work = (work.view(rows, width // 128, 128) @ hadamard).view(rows, width)
    if svh is not None:
        work = work * svh.float()
    return work.to(torch.float16) if store_fp16 else work


def _reference_full_rotation(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    router_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
) -> torch.Tensor:
    device = x.device
    experts = int(w2.shape[0])
    intermediate = int(w2.shape[1]) * 16
    hidden = int(w2.shape[2]) * 16
    hadamard = _hadamard_128(device)
    gate_weights = torch.stack(
        [_reconstruct_native(w13[0, expert]) for expert in range(experts)]
    ).to(device)
    up_weights = torch.stack(
        [_reconstruct_native(w13[1, expert]) for expert in range(experts)]
    ).to(device)
    down_weights = torch.stack(
        [_reconstruct_native(w2[expert]) for expert in range(experts)]
    ).to(device)
    gate_svh = intermediate_rotations[:, :intermediate]
    up_svh = intermediate_rotations[:, intermediate : 2 * intermediate]
    down_suh = intermediate_rotations[:, 2 * intermediate :]
    output = torch.zeros((int(x.shape[0]), hidden), dtype=torch.float32, device=device)
    for token in range(int(x.shape[0])):
        for slot in range(int(local_ids.shape[1])):
            expert = int(local_ids[token, slot])
            source = x[token : token + 1].to(torch.float16)
            gate_a = _had128(
                source,
                hadamard,
                suh=gate_suh[expert],
                store_fp16=True,
            )
            up_a = _had128(
                source,
                hadamard,
                suh=up_suh[expert],
                store_fp16=True,
            )
            gate = (gate_a.float() @ gate_weights[expert].float()).to(torch.float16)
            up = (up_a.float() @ up_weights[expert].float()).to(torch.float16)
            gate = _had128(
                gate,
                hadamard,
                svh=gate_svh[expert],
                store_fp16=True,
            )
            up = _had128(
                up,
                hadamard,
                svh=up_svh[expert],
                store_fp16=True,
            )
            activated = (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(
                torch.float16
            )
            down_a = _had128(
                activated,
                hadamard,
                suh=down_suh[expert],
                store_fp16=True,
            )
            down = (down_a.float() @ down_weights[expert].float()).to(torch.float16)
            route = _had128(
                down,
                hadamard,
                svh=down_svh[expert],
                store_fp16=False,
            )
            output[token] += router_weights[token, slot] * route[0]
    return output


def _reference_adapter_stages(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    router_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    output_local_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logical-BF16 stage oracle with FP16 transformed GEMM boundaries."""
    device = x.device
    experts = int(w2.shape[0])
    intermediate = int(w2.shape[1]) * 16
    hidden = int(w2.shape[2]) * 16
    topk = int(local_ids.shape[1])
    rows = int(x.shape[0]) * topk
    hadamard = _hadamard_128(device)
    gate_weights = torch.stack(
        [_reconstruct_native(w13[0, expert]) for expert in range(experts)]
    ).to(device)
    up_weights = torch.stack(
        [_reconstruct_native(w13[1, expert]) for expert in range(experts)]
    ).to(device)
    down_weights = torch.stack(
        [_reconstruct_native(w2[expert]) for expert in range(experts)]
    ).to(device)
    gate_svh = intermediate_rotations[:, :intermediate]
    up_svh = intermediate_rotations[:, intermediate : 2 * intermediate]
    down_suh = intermediate_rotations[:, 2 * intermediate :]
    fc1 = torch.empty((rows, 2 * intermediate), dtype=torch.bfloat16, device=device)
    activated = torch.empty((rows, intermediate), dtype=torch.bfloat16, device=device)
    route_output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    for token in range(int(x.shape[0])):
        for slot in range(topk):
            row = token * topk + slot
            expert = int(local_ids[token, slot])
            output_expert = (
                expert
                if output_local_ids is None
                else int(output_local_ids[token, slot])
            )
            source = x[token : token + 1].to(torch.float16)
            gate_a = _had128(
                source,
                hadamard,
                suh=gate_suh[expert],
                store_fp16=True,
            )
            up_a = _had128(
                source,
                hadamard,
                suh=up_suh[expert],
                store_fp16=True,
            )
            gate_transformed = (gate_a.float() @ gate_weights[expert].float()).to(
                torch.float16
            )
            up_transformed = (up_a.float() @ up_weights[expert].float()).to(
                torch.float16
            )
            gate = _had128(
                gate_transformed,
                hadamard,
                svh=gate_svh[expert],
                store_fp16=False,
            ).to(torch.bfloat16)
            up = _had128(
                up_transformed,
                hadamard,
                svh=up_svh[expert],
                store_fp16=False,
            ).to(torch.bfloat16)
            fc1[row, :intermediate] = gate[0]
            fc1[row, intermediate:] = up[0]
            activated[row] = (torch.nn.functional.silu(gate.float()) * up.float()).to(
                torch.bfloat16
            )[0]
            down_a = _had128(
                activated[row : row + 1],
                hadamard,
                suh=down_suh[expert],
                store_fp16=True,
            )
            down_transformed = (down_a.float() @ down_weights[expert].float()).to(
                torch.float16
            )
            route_output[row] = _had128(
                down_transformed,
                hadamard,
                svh=down_svh[output_expert],
                store_fp16=False,
            ).to(torch.bfloat16)[0]
    output = torch.zeros(
        (int(x.shape[0]), hidden),
        dtype=torch.float32,
        device=device,
    )
    for token in range(int(x.shape[0])):
        for slot in range(topk):
            row = token * topk + slot
            output[token] += router_weights[token, slot] * route_output[row].float()
    return fc1, activated, route_output, output


def _reference_adapter_fc2(
    activated: torch.Tensor,
    local_ids: torch.Tensor,
    w2: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    output_local_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    device = activated.device
    experts = int(w2.shape[0])
    intermediate = int(w2.shape[1]) * 16
    hidden = int(w2.shape[2]) * 16
    hadamard = _hadamard_128(device)
    down_weights = torch.stack(
        [_reconstruct_native(w2[expert]) for expert in range(experts)]
    ).to(device)
    down_suh = intermediate_rotations[:, 2 * intermediate :]
    routes = torch.empty(
        (int(activated.shape[0]), hidden),
        dtype=torch.bfloat16,
        device=device,
    )
    for row in range(int(activated.shape[0])):
        expert = int(local_ids.view(-1)[row])
        output_expert = (
            expert if output_local_ids is None else int(output_local_ids.view(-1)[row])
        )
        down_a = _had128(
            activated[row : row + 1],
            hadamard,
            suh=down_suh[expert],
            store_fp16=True,
        )
        down_transformed = (down_a.float() @ down_weights[expert].float()).to(
            torch.float16
        )
        routes[row] = _had128(
            down_transformed,
            hadamard,
            svh=down_svh[output_expert],
            store_fp16=False,
        ).to(torch.bfloat16)[0]
    return routes


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major == 12 and minor in (0, 1)


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
def test_planned_full_rotation_matches_reference_and_captures(
    input_dtype: torch.dtype,
) -> None:
    torch.manual_seed(20260721)
    device = torch.device("cuda", torch.cuda.current_device())
    experts, hidden, intermediate = 2, 128, 128
    bits = 3
    tile_config = (64, 128, 64, 128)
    w13 = torch.randint(
        -32768,
        32767,
        (2, experts, hidden // 16, intermediate // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    w2 = torch.randint(
        -32768,
        32767,
        (experts, intermediate // 16, hidden // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    gate_suh = scales((experts, hidden)).contiguous()
    up_suh = scales((experts, hidden)).contiguous()
    intermediate_rotations = scales((experts, 3 * intermediate)).contiguous()
    down_svh = scales((experts, hidden)).contiguous()
    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        codebook="mcg",
        mcg=0xCBAC1FED,
        tile_config=tile_config,
    )
    assert weights.w13.data_ptr() == w13.data_ptr()
    assert weights.w2.data_ptr() == w2.data_ptr()

    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=2,
            num_topk=2,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=4,
            block_size_m=8,
            trellis_bits=bits,
            tile_config=tile_config,
            input_dtype=input_dtype,
            device=device,
        )
    )
    assert plan.fused_launch.moe_block_size == 8
    assert plan.fused_launch.full_rotation
    assert {launch.route_ids_dtype for launch in plan.identity_sums} == {
        torch.int32,
        torch.int64,
    }
    assert all(launch.full_rotation for launch in plan.mapped_sums)

    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    x = (torch.randn((2, hidden), device=device) * 1.0e-3).to(input_dtype)
    local_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    global_ids = torch.tensor([[1, 3], [3, 1]], dtype=torch.int64, device=device)
    router_weights = torch.tensor(
        [[0.65, 0.35], [0.2, 0.8]], dtype=torch.float32, device=device
    )
    route_map = torch.tensor([0, 0, 0, 1], dtype=torch.int32, device=device)
    output_map = torch.tensor([-1, 0, -1, 1], dtype=torch.int32, device=device)
    external_output = torch.empty((2, hidden), dtype=torch.float32, device=device)

    mapped = trellis_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=global_ids,
        route_expert_map=route_map,
        output_expert_map=output_map,
        output=external_output,
    )
    assert mapped.sum_expert_map is output_map
    assert mapped.topk_sum_launch is plan.topk_sum_launch(
        torch.int64,
        mapped=True,
    )
    mapped_output = trellis_moe.run(binding=mapped)
    torch.cuda.synchronize(device)
    assert mapped_output.data_ptr() == external_output.data_ptr()
    mapped_eager = mapped_output.clone()

    identity = trellis_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=local_ids,
    )
    identity_output = identity.run()
    torch.cuda.synchronize(device)
    assert identity_output.dtype == torch.float32
    assert torch.allclose(identity_output, mapped_eager, rtol=2.0e-3, atol=2.0e-3)

    reference = _reference_full_rotation(
        x,
        local_ids,
        router_weights,
        w13,
        w2,
        gate_suh,
        up_suh,
        intermediate_rotations,
        down_svh,
    )
    relative_error = (mapped_eager - reference).norm() / reference.norm().clamp_min(
        1.0e-9
    )
    cosine = torch.nn.functional.cosine_similarity(
        mapped_eager.flatten(), reference.flatten(), dim=0
    )
    assert float(relative_error) <= 2.0e-2
    assert float(cosine) >= 0.999

    mapped = trellis_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=global_ids,
        route_expert_map=route_map,
        output_expert_map=output_map,
        output=external_output,
    )
    mapped.run()
    torch.cuda.synchronize(device)
    allocated_before = torch.cuda.memory_allocated(device)
    mapped.run()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) == allocated_before

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = mapped.run()
    graph.replay()
    torch.cuda.synchronize(device)
    assert captured_output.data_ptr() == external_output.data_ptr()
    assert torch.allclose(captured_output, mapped_eager, rtol=2.0e-3, atol=2.0e-3)


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
def test_planned_full_rotation_small_m_partial_blocks(m: int) -> None:
    """Small-m coverage at production geometry, with m < plan capacity.

    Motivated by vLLM issue #183, which reported that widening the Trellis window
    (VLLM_EXL3_TRELLIS_MIN_M=1) so an MTP-N draft's m=1..N GEMMs stay on the fused
    path silently corrupts output. m < moe_block_size means the route packer emits
    mostly-padding blocks (at m=3, topk=8 roughly 1-3 real rows of 8), so padding
    masking is load-bearing and was previously untested: the only numerical test on
    this path ran m == max_tokens == 2 with topk=2 and a non-production tile.

    Three oracles:
      * per-token bitwise equality against an m=1 run of the same token. A token's
        output depends only on its own routes, so batching must not change a bit.
      * the scratch arena pre-filled with 0xFF (NaN in fp32/fp16) before every
        bind, so any read of a padding/uninitialised slot surfaces as NaN.
      * plan capacity 32 vs m, i.e. the window-widening regime itself.
    """
    torch.manual_seed(20260726)
    device = torch.device("cuda", torch.cuda.current_device())
    experts, hidden, intermediate = 32, 1024, 1024
    bits, topk, capacity = 3, 8, 32
    tile_config = (64, 256, 64, 256)

    w13 = torch.randint(
        -32768,
        32767,
        (2, experts, hidden // 16, intermediate // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    w2 = torch.randint(
        -32768,
        32767,
        (experts, intermediate // 16, hidden // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=scales((experts, hidden)).contiguous(),
        up_suh=scales((experts, hidden)).contiguous(),
        intermediate_rotations=scales((experts, 3 * intermediate)).contiguous(),
        down_svh=scales((experts, hidden)).contiguous(),
        codebook="mcg",
        mcg=0xCBAC1FED,
        tile_config=tile_config,
    )
    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=capacity,
            num_topk=topk,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=experts,
            block_size_m=8,
            trellis_bits=bits,
            tile_config=tile_config,
            input_dtype=torch.bfloat16,
            device=device,
        )
    )
    assert plan.fused_launch.moe_block_size == 8
    assert plan.fused_launch.full_rotation

    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)

    x = (torch.randn((m, hidden), device=device) * 1.0e-3).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(experts, device=device)[:topk] for _ in range(m)]
    ).to(torch.int32)
    router_weights = torch.rand((m, topk), dtype=torch.float32, device=device)
    router_weights /= router_weights.sum(dim=1, keepdim=True)

    def _run(rows: slice) -> torch.Tensor:
        # NaN-poison the arena so a padding-slot read cannot pass silently.
        scratch.fill_(0xFF)
        binding = trellis_moe.bind(
            plan,
            scratch=scratch,
            a=x[rows].contiguous(),
            weights=weights,
            topk_weights=router_weights[rows].contiguous(),
            topk_ids=ids[rows].contiguous(),
        )
        out = trellis_moe.run(binding=binding)
        torch.cuda.synchronize(device)
        return out.clone()

    batched = _run(slice(0, m))
    assert not torch.isnan(batched).any(), (
        f"NaN in fused output at m={m}: a padding or uninitialised arena slot was read"
    )

    for row in range(m):
        single = _run(slice(row, row + 1))
        assert not torch.isnan(single).any()
        assert torch.equal(batched[row], single[0]), (
            f"row {row} of an m={m} batch differs from its own m=1 run; a token's "
            "output must not depend on how many other tokens share the batch"
        )


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("m", [1, 2, 3])
def test_planned_full_rotation_capture_below_capacity(m: int) -> None:
    """CUDA-graph capture and replay at m strictly below plan capacity.

    This is the surface vLLM #183 actually leaves untested. The existing capture
    test captures at ``m == max_tokens``, and a small-m eager check does not cover
    capture: ``bind`` runs inside the captured region, so the route-pack grid, the
    ``kernel_workspace`` zero-fill and the active-m constants are all baked into
    the graph. If any of those were captured for the wrong m, replay would produce
    stale or mismatched results while eager execution stayed correct -- which is
    exactly a "short prompts pass, long context corrupts" signature once an
    MTP-N draft replays its captured graph.

    Asserts replay matches the eager result for the same inputs bit-for-bit, and
    that a second replay is stable (no dependence on scratch left over from the
    capture pass).
    """
    torch.manual_seed(20260726)
    device = torch.device("cuda", torch.cuda.current_device())
    experts, hidden, intermediate = 32, 1024, 1024
    bits, topk, capacity = 3, 8, 32
    tile_config = (64, 256, 64, 256)

    w13 = torch.randint(
        -32768,
        32767,
        (2, experts, hidden // 16, intermediate // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    w2 = torch.randint(
        -32768,
        32767,
        (experts, intermediate // 16, hidden // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=scales((experts, hidden)).contiguous(),
        up_suh=scales((experts, hidden)).contiguous(),
        intermediate_rotations=scales((experts, 3 * intermediate)).contiguous(),
        down_svh=scales((experts, hidden)).contiguous(),
        codebook="mcg",
        mcg=0xCBAC1FED,
        tile_config=tile_config,
    )
    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=capacity,
            num_topk=topk,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=experts,
            block_size_m=8,
            trellis_bits=bits,
            tile_config=tile_config,
            input_dtype=torch.bfloat16,
            device=device,
        )
    )
    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)

    x = (torch.randn((m, hidden), device=device) * 1.0e-3).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(experts, device=device)[:topk] for _ in range(m)]
    ).to(torch.int32)
    router_weights = torch.rand((m, topk), dtype=torch.float32, device=device)
    router_weights /= router_weights.sum(dim=1, keepdim=True)

    binding = trellis_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=ids,
    )
    eager = binding.run().clone()
    torch.cuda.synchronize(device)
    assert not torch.isnan(eager).any()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = binding.run()
    graph.replay()
    torch.cuda.synchronize(device)
    assert not torch.isnan(captured).any(), (
        f"NaN after graph replay at m={m} (capacity {capacity})"
    )
    assert torch.equal(captured, eager), (
        f"graph replay at m={m} below capacity {capacity} disagrees with eager; "
        "capture baked constants or a route-pack grid for the wrong m"
    )

    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(captured, eager), (
        f"second replay at m={m} drifted; replay depends on scratch state left "
        "over from the capture pass"
    )


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_adapter_planning_is_opt_in_and_preserves_default_arena() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    common = dict(
        max_tokens=5,
        num_topk=2,
        num_experts=2,
        hidden_size=128,
        intermediate_size=128,
        route_num_experts=2,
        block_size_m=8,
        trellis_bits=3,
        tile_config=(64, 128, 64, 128),
        input_dtype=torch.bfloat16,
        device=device,
    )
    default_plan = trellis_moe.plan(trellis_moe.Caps(**common))
    explicit_legacy = trellis_moe.plan(trellis_moe.Caps(**common, adapter_aware=False))
    assert default_plan.scratch_nbytes == explicit_legacy.scratch_nbytes
    assert default_plan.fused_launch.adapter_phase == 0
    assert default_plan.fc1_launch is None
    assert default_plan.fc2_launch is None
    assert tuple(spec.name for spec in default_plan._arena_layout.views) == (
        "intermediate_cache13",
        "intermediate_cache2",
        "output",
        "fc1_c_tmp",
        "fc2_c_tmp",
        "packed_route_indices",
        "block_expert_ids",
        "packed_route_count",
        "expert_offsets",
        "expert_counts",
        "rotation_a_gate",
        "rotation_a_up",
        "kernel_workspace",
    )

    routed_rows = common["max_tokens"] * common["num_topk"]
    fc1_cols = 2 * common["intermediate_size"]
    route_slots = routed_rows + common["route_num_experts"] * (
        common["block_size_m"] - 1
    )
    if routed_rows < common["route_num_experts"]:
        route_slots = min(
            routed_rows * common["block_size_m"],
            route_slots,
        )
    route_blocks = (route_slots + common["block_size_m"] - 1) // common["block_size_m"]
    scratch_capacity = default_plan._sms * 4 * common["block_size_m"] * 256

    def packed_tmp_elements(size_n: int) -> int:
        elements = min(size_n * route_slots, scratch_capacity)
        if common["block_size_m"] == 8:
            elements *= 2
        return max(elements, 1)

    expected_buffer_geometry = {
        "routed_rows": routed_rows,
        "fc1_cols": fc1_cols,
        "route_slots": route_slots,
        "route_blocks": route_blocks,
        "fc1_c_tmp_elements": packed_tmp_elements(fc1_cols),
        "fc2_c_tmp_elements": packed_tmp_elements(common["hidden_size"]),
        "intermediate_cache13_elements": routed_rows
        * max(fc1_cols, common["hidden_size"]),
        "intermediate_cache2_elements": routed_rows * common["intermediate_size"],
        "block_size_m": common["block_size_m"],
        "rotation_a_elements": routed_rows * common["hidden_size"],
    }
    assert {
        name: getattr(default_plan.buffer_plan, name)
        for name in expected_buffer_geometry
    } == expected_buffer_geometry

    fp16_bytes = torch.empty((), dtype=torch.float16).element_size()
    fp32_bytes = torch.empty((), dtype=torch.float32).element_size()
    int32_bytes = torch.empty((), dtype=torch.int32).element_size()
    legacy_sizes = (
        (
            "intermediate_cache13",
            expected_buffer_geometry["intermediate_cache13_elements"] * fp16_bytes,
        ),
        (
            "intermediate_cache2",
            expected_buffer_geometry["intermediate_cache2_elements"] * fp16_bytes,
        ),
        (
            "output",
            common["max_tokens"] * common["hidden_size"] * fp32_bytes,
        ),
        (
            "fc1_c_tmp",
            expected_buffer_geometry["fc1_c_tmp_elements"] * fp32_bytes,
        ),
        (
            "fc2_c_tmp",
            expected_buffer_geometry["fc2_c_tmp_elements"] * fp32_bytes,
        ),
        ("packed_route_indices", route_slots * int32_bytes),
        ("block_expert_ids", route_blocks * int32_bytes),
        ("packed_route_count", int32_bytes),
        (
            "expert_offsets",
            (common["route_num_experts"] + 1) * int32_bytes,
        ),
        (
            "expert_counts",
            common["route_num_experts"] * int32_bytes,
        ),
        (
            "rotation_a_gate",
            expected_buffer_geometry["rotation_a_elements"] * fp16_bytes,
        ),
        (
            "rotation_a_up",
            expected_buffer_geometry["rotation_a_elements"] * fp16_bytes,
        ),
        (
            "kernel_workspace",
            (default_plan._sms * 4 + 2) * int32_bytes,
        ),
    )
    expected_legacy_offsets: dict[str, int] = {}
    expected_legacy_nbytes = 0
    for name, nbytes in legacy_sizes:
        expected_legacy_nbytes = ((expected_legacy_nbytes + 255) // 256) * 256
        expected_legacy_offsets[name] = expected_legacy_nbytes
        expected_legacy_nbytes += nbytes
    expected_legacy_nbytes = ((expected_legacy_nbytes + 255) // 256) * 256
    assert {
        spec.name: spec.offset_bytes for spec in default_plan._arena_layout.views
    } == expected_legacy_offsets
    assert default_plan.scratch_nbytes == max(expected_legacy_nbytes, 1)

    adapter_plan = trellis_moe.plan(trellis_moe.Caps(**common, adapter_aware=True))
    logical_bytes = (
        common["max_tokens"]
        * common["num_topk"]
        * max(2 * common["intermediate_size"], common["hidden_size"])
        * torch.empty((), dtype=torch.bfloat16).element_size()
    )
    transformed_bytes = (
        common["max_tokens"]
        * common["num_topk"]
        * common["intermediate_size"]
        * torch.empty((), dtype=torch.float16).element_size()
    )
    output_expert_bytes = (
        (
            common["max_tokens"]
            * common["num_topk"]
            * torch.empty((), dtype=torch.int32).element_size()
            + 255
        )
        // 256
        * 256
    )
    assert adapter_plan.scratch_nbytes == (
        default_plan.scratch_nbytes
        + output_expert_bytes
        + logical_bytes
        + transformed_bytes
    )
    assert adapter_plan.fc1_launch is not None
    assert adapter_plan.fc1_launch.adapter_phase == 1
    assert adapter_plan.fc2_launch is not None
    assert adapter_plan.fc2_launch.adapter_phase == 2
    assert tuple(view.name for view in adapter_plan._arena_layout.views[-3:]) == (
        "output_expert_ids",
        "transformed_activation",
        "logical_io",
    )
    default_offsets = {
        spec.name: spec.offset_bytes for spec in default_plan._arena_layout.views
    }
    assert {
        spec.name: spec.offset_bytes
        for spec in adapter_plan._arena_layout.views
        if spec.name
        not in {"output_expert_ids", "logical_io", "transformed_activation"}
    } == default_offsets

    spec = default_plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
    ids = torch.zeros((1, 2), dtype=torch.int32, device=device)
    router = torch.full((1, 2), 0.5, dtype=torch.float32, device=device)
    w13 = torch.zeros((2, 2, 8, 8, 48), dtype=torch.int16, device=device)
    w2 = torch.zeros((2, 8, 8, 48), dtype=torch.int16, device=device)
    edge = torch.ones((2, 128), dtype=torch.float16, device=device)
    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=edge,
        up_suh=edge.clone(),
        intermediate_rotations=torch.ones((2, 384), dtype=torch.float16, device=device),
        down_svh=edge.clone(),
        tile_config=(64, 128, 64, 128),
    )
    legacy_binding = trellis_moe.bind(
        default_plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router,
        topk_ids=ids,
    )
    with pytest.raises(RuntimeError, match="adapter_aware=True"):
        trellis_moe.run_fc1(legacy_binding)
    adapter_spec = adapter_plan.scratch_specs()[0]
    short_scratch = torch.empty(
        (adapter_spec.shape[0] - 1,),
        dtype=adapter_spec.dtype,
        device=adapter_spec.device,
    )
    with pytest.raises(ValueError, match="requires"):
        trellis_moe.bind(
            adapter_plan,
            scratch=short_scratch,
            a=x,
            weights=weights,
            topk_weights=router,
            topk_ids=ids,
        )

    # Alias rejection must precede every scratch write. Point a valid route map
    # at the kernel-workspace bytes that bind normally clears, then prove the
    # rejected immutable map remains byte-identical.
    alias_scratch = torch.full(
        adapter_spec.shape,
        0xA5,
        dtype=adapter_spec.dtype,
        device=adapter_spec.device,
    )
    alias_views = adapter_plan._arena_layout.materialize(alias_scratch)
    alias_map = alias_views["kernel_workspace"][: common["route_num_experts"]]
    alias_map.copy_(
        torch.arange(
            common["route_num_experts"],
            dtype=torch.int32,
            device=device,
        )
    )
    alias_snapshot = alias_map.view(torch.uint8).clone()
    with pytest.raises(ValueError, match="scratch overlaps immutable route_expert_map"):
        trellis_moe.bind(
            adapter_plan,
            scratch=alias_scratch,
            a=x,
            weights=weights,
            topk_weights=router,
            topk_ids=ids,
            route_expert_map=alias_map,
        )
    torch.cuda.synchronize(device)
    assert torch.equal(alias_map.view(torch.uint8), alias_snapshot)


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_legacy_plan_separates_local_and_raw_expert_domains() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    local_experts, route_experts = 4, 2
    hidden = intermediate = 128
    topk = 2
    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=1,
            num_topk=topk,
            num_experts=local_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=route_experts,
            block_size_m=8,
            trellis_bits=3,
            tile_config=(64, 128, 64, 128),
            input_dtype=torch.bfloat16,
            device=device,
            adapter_aware=False,
        )
    )
    torch.manual_seed(20260730)

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    weights = trellis_moe.prepare_weights(
        torch.randint(
            -32768,
            32767,
            (2, local_experts, hidden // 16, intermediate // 16, 48),
            dtype=torch.int16,
            device=device,
        ),
        torch.randint(
            -32768,
            32767,
            (local_experts, intermediate // 16, hidden // 16, 48),
            dtype=torch.int16,
            device=device,
        ),
        gate_suh=scales((local_experts, hidden)).contiguous(),
        up_suh=scales((local_experts, hidden)).contiguous(),
        intermediate_rotations=scales((local_experts, 3 * intermediate)).contiguous(),
        down_svh=scales((local_experts, hidden)).contiguous(),
        tile_config=(64, 128, 64, 128),
    )
    x = (torch.randn((1, hidden), device=device) * 1.0e-3).to(torch.bfloat16)
    router = torch.tensor([[0.25, 0.75]], dtype=torch.float32, device=device)

    def execute(ids: torch.Tensor, expert_map: torch.Tensor | None):
        scratch_spec = plan.scratch_specs()[0]
        binding = trellis_moe.bind(
            plan,
            scratch=torch.empty(
                scratch_spec.shape,
                dtype=scratch_spec.dtype,
                device=scratch_spec.device,
            ),
            a=x,
            weights=weights,
            topk_weights=router,
            topk_ids=ids,
            route_expert_map=expert_map,
        )
        output = binding.run().clone()
        torch.cuda.synchronize(device)
        return binding, output

    identity, identity_output = execute(
        torch.tensor([[2, 3]], dtype=torch.int32, device=device),
        None,
    )
    mapped, mapped_output = execute(
        torch.tensor([[0, 1]], dtype=torch.int64, device=device),
        torch.tensor([2, 3], dtype=torch.int32, device=device),
    )

    for binding in (identity, mapped):
        assert binding.expert_offsets.numel() == local_experts + 1
        assert binding.expert_counts.numel() == local_experts
        assert binding.block_expert_ids[:2].tolist() == [2, 3]
        assert int(binding.packed_route_count.item()) == 16
    assert torch.isfinite(identity_output).all()
    assert torch.equal(mapped_output, identity_output)


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize(
    ("bits", "hidden", "intermediate", "block_size_m", "int32_weights"),
    [
        (3, 128, 128, 8, False),
        (4, 128, 128, 8, False),
        (5, 128, 128, 8, False),
        (6, 128, 128, 8, False),
        (3, 384, 128, 8, False),
        (3, 256, 256, 16, False),
        (3, 128, 128, 8, True),
    ],
)
def test_adapter_logical_stages_match_reference_and_capture(
    bits: int,
    hidden: int,
    intermediate: int,
    block_size_m: int,
    int32_weights: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(
        20260728 + bits + hidden + intermediate + block_size_m + int(int32_weights)
    )
    device = torch.device("cuda", torch.cuda.current_device())
    experts = 2
    topk, capacity, m = 2, 5, 3
    tile_config = (64, 128, 64, 128)
    w13_i16 = torch.randint(
        -32768,
        32767,
        (2, experts, hidden // 16, intermediate // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    w2_i16 = torch.randint(
        -32768,
        32767,
        (experts, intermediate // 16, hidden // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    w13 = w13_i16.view(torch.int32) if int32_weights else w13_i16
    w2 = w2_i16.view(torch.int32) if int32_weights else w2_i16

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    gate_suh = scales((experts, hidden)).contiguous()
    up_suh = scales((experts, hidden)).contiguous()
    intermediate_rotations = scales((experts, 3 * intermediate)).contiguous()
    down_svh = scales((experts, hidden)).contiguous()
    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        codebook="mcg",
        mcg=0xCBAC1FED,
        tile_config=tile_config,
    )
    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=capacity,
            num_topk=topk,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=experts,
            block_size_m=block_size_m,
            trellis_bits=bits,
            tile_config=tile_config,
            input_dtype=torch.bfloat16,
            device=device,
            adapter_aware=True,
        )
    )
    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    x_magnitude = torch.linspace(
        0.125,
        0.875,
        steps=m * hidden,
        dtype=torch.float32,
        device=device,
    ).view(m, hidden)
    x_sign = torch.where(
        torch.arange(m * hidden, device=device).view(m, hidden) % 3 == 0,
        -1.0,
        1.0,
    )
    x = (x_magnitude * x_sign).to(torch.bfloat16)
    # Logical route rows are token*topk+slot while the expert pack order is
    # deliberately shuffled relative to that row order.
    local_ids = torch.tensor(
        [[1, 0], [0, 1], [1, 0]],
        dtype=torch.int32,
        device=device,
    )
    router_weights = torch.tensor(
        [[0.7, 0.3], [0.2, 0.8], [0.55, 0.45]],
        dtype=torch.float32,
        device=device,
    )
    reference_fc1, reference_activation, reference_routes, reference_output = (
        _reference_adapter_stages(
            x,
            local_ids,
            router_weights,
            w13_i16,
            w2_i16,
            gate_suh,
            up_suh,
            intermediate_rotations,
            down_svh,
        )
    )
    binding = trellis_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=local_ids,
    )
    assert binding.logical_io is not None
    assert binding.transformed_activation is not None
    assert (
        binding.transformed_activation.data_ptr()
        != binding.intermediate_cache2.data_ptr()
    )
    transformed_ptr = binding.transformed_activation.data_ptr()
    activation_ptr = binding.intermediate_cache2.data_ptr()
    binding.logical_io.fill_(float("nan"))
    binding.intermediate_cache2.view(torch.bfloat16).fill_(float("nan"))
    binding.transformed_activation.fill_(float("nan"))
    assert binding.logical_activation is not None
    assert binding.logical_fc2_output is not None
    assert int(binding.packed_route_count.item()) == 0
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.activation_output(binding)
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.run_fc2(binding, binding.logical_activation)
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.run_sum(binding, binding.logical_fc2_output)

    route_pack_calls = 0
    real_route_pack = trellis_impl.pack_topk_routes_by_expert

    def counted_route_pack(*args, **kwargs):
        nonlocal route_pack_calls
        route_pack_calls += 1
        return real_route_pack(*args, **kwargs)

    monkeypatch.setattr(
        trellis_impl,
        "pack_topk_routes_by_expert",
        counted_route_pack,
    )

    fc1_output = trellis_moe.run_fc1(binding)
    torch.cuda.synchronize(device)
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.run_sum(binding, binding.logical_fc2_output)
    assert route_pack_calls == 1
    assert fc1_output.dtype == torch.bfloat16
    assert tuple(fc1_output.shape) == (m * topk, 2 * intermediate)
    assert tuple(fc1_output.stride()) == (2 * intermediate, 1)
    assert fc1_output.is_contiguous()
    reference_fc1_f32 = reference_fc1.float()
    fc1_relative_error = (
        fc1_output.float() - reference_fc1_f32
    ).norm() / reference_fc1_f32.norm().clamp_min(1.0e-9)
    fc1_cosine = torch.nn.functional.cosine_similarity(
        fc1_output.float().flatten(),
        reference_fc1_f32.flatten(),
        dim=0,
    )
    assert float(reference_fc1_f32.norm()) > 1.0
    assert float(fc1_relative_error) <= 2.5e-2
    assert float(fc1_cosine) >= 0.999
    assert torch.isnan(binding.logical_io.view(-1)[m * topk * 2 * intermediate :]).all()
    fc1_logical_snapshot = binding.logical_io.view(-1).clone()

    activated = trellis_moe.activation_output(binding)
    assert activated.is_contiguous()
    assert activated.dtype == torch.bfloat16
    assert activated.data_ptr() == binding.intermediate_cache2.data_ptr()
    with pytest.raises(ValueError, match="exact live view"):
        trellis_moe.run_fc2(binding, activated.clone())
    gate, up = fc1_output.split(intermediate, dim=1)
    caller_activation = (torch.nn.functional.silu(gate.float()) * up.float()).to(
        torch.bfloat16
    )
    assert caller_activation.is_contiguous()
    assert torch.allclose(
        caller_activation,
        reference_activation,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    activation_magnitude = torch.linspace(
        0.125,
        0.875,
        steps=m * topk * intermediate,
        dtype=torch.float32,
        device=device,
    ).view(m * topk, intermediate)
    activation_sign = torch.where(
        torch.arange(
            m * topk * intermediate,
            device=device,
        ).view(m * topk, intermediate)
        % 2
        == 0,
        1.0,
        -1.0,
    )
    independent_activation = (activation_magnitude * activation_sign).to(torch.bfloat16)
    reference_routes = _reference_adapter_fc2(
        independent_activation,
        local_ids,
        w2_i16,
        intermediate_rotations,
        down_svh,
    )
    reference_output = (
        reference_routes.view(m, topk, hidden).float() * router_weights[:, :, None]
    ).sum(dim=1)
    activated.copy_(independent_activation)
    route_output = trellis_moe.run_fc2(binding, activated)
    torch.cuda.synchronize(device)
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.run_fc2(binding, activated)
    assert route_pack_calls == 1
    assert route_output.dtype == torch.bfloat16
    assert tuple(route_output.shape) == (m * topk, hidden)
    assert tuple(route_output.stride()) == (hidden, 1)
    assert route_output.is_contiguous()
    assert torch.allclose(
        route_output,
        reference_routes,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.equal(activated, independent_activation)
    phase1_live_end = m * topk * 2 * intermediate
    phase2_live_end = m * topk * hidden
    if phase2_live_end < phase1_live_end:
        assert torch.equal(
            binding.logical_io.view(-1)[phase2_live_end:phase1_live_end],
            fc1_logical_snapshot[phase2_live_end:phase1_live_end],
        )
    assert torch.isnan(
        binding.logical_io.view(-1)[max(phase1_live_end, phase2_live_end) :]
    ).all()
    assert torch.isnan(
        binding.intermediate_cache2.view(torch.bfloat16).view(
            capacity * topk,
            intermediate,
        )[m * topk :]
    ).all()
    assert torch.isnan(
        binding.transformed_activation.view(
            capacity * topk,
            intermediate,
        )[m * topk :]
    ).all()

    # Simulate the caller's W2 LoRA accumulation into the unweighted logical
    # route output. The sum must apply each router weight exactly once to the
    # combined BF16 base+LoRA value.
    route_delta = (
        torch.linspace(
            -1.25,
            1.25,
            steps=m * topk * hidden,
            dtype=torch.float32,
            device=device,
        )
        .view(m * topk, hidden)
        .to(torch.bfloat16)
    )
    route_output.add_(route_delta)
    combined_routes = route_output.clone()
    combined_reference_output = (
        combined_routes.view(m, topk, hidden).float() * router_weights[:, :, None]
    ).sum(dim=1)

    output = trellis_moe.run_sum(binding, route_output)
    torch.cuda.synchronize(device)
    with pytest.raises(RuntimeError, match="out of order"):
        trellis_moe.run_sum(binding, route_output)
    assert route_pack_calls == 1
    assert output.dtype == torch.float32
    assert torch.allclose(
        output,
        combined_reference_output,
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    activated.copy_(independent_activation)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)
    calls_before = route_pack_calls
    trellis_moe.run_fc1(binding)
    assert route_pack_calls == calls_before + 1
    activated.copy_(independent_activation)
    replay_routes = trellis_moe.run_fc2(binding, activated)
    replay_output = trellis_moe.run_sum(binding, replay_routes)
    torch.cuda.synchronize(device)
    assert route_pack_calls == calls_before + 1
    assert torch.cuda.max_memory_allocated(device) <= allocated_before
    assert torch.allclose(
        replay_output,
        reference_output,
        rtol=3.0e-2,
        atol=3.0e-2,
    )

    if (
        bits == 3
        and hidden == 128
        and intermediate == 128
        and block_size_m == 8
        and not int32_weights
    ):
        graph_activation = independent_activation.clone()
        graph_ids = local_ids.clone()
        graph_route_map = torch.tensor(
            [0, 1],
            dtype=torch.int32,
            device=device,
        )
        graph_output_map = torch.tensor(
            [1, 0],
            dtype=torch.int32,
            device=device,
        )
        graph_scratch = torch.empty_like(scratch)
        captured_fc1 = torch.empty_like(reference_fc1)

        # Binding mapped metadata is scratch-only: it allocates no CUDA memory
        # and performs no host-synchronizing value reduction.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before_bind = torch.cuda.memory_allocated(device)
        mapped_probe = trellis_moe.bind(
            plan,
            scratch=graph_scratch,
            a=x,
            weights=weights,
            topk_weights=router_weights,
            topk_ids=graph_ids,
            route_expert_map=graph_route_map,
            output_expert_map=graph_output_map,
        )
        torch.cuda.synchronize(device)
        assert torch.cuda.max_memory_allocated(device) <= allocated_before_bind
        assert mapped_probe.sum_expert_map is graph_output_map

        graph = torch.cuda.CUDAGraph()
        calls_before = route_pack_calls
        graph_binding = None
        with torch.cuda.graph(graph):
            graph_binding = trellis_moe.bind(
                plan,
                scratch=graph_scratch,
                a=x,
                weights=weights,
                topk_weights=router_weights,
                topk_ids=graph_ids,
                route_expert_map=graph_route_map,
                output_expert_map=graph_output_map,
            )
            graph_fc1 = trellis_moe.run_fc1(graph_binding)
            captured_fc1.copy_(graph_fc1)
            graph_activated = trellis_moe.activation_output(graph_binding)
            graph_activated.copy_(graph_activation)
            captured_routes = trellis_moe.run_fc2(graph_binding, graph_activated)
            captured_output = trellis_moe.run_sum(graph_binding, captured_routes)
        assert graph_binding is not None
        assert route_pack_calls == calls_before + 1
        initial_captured_fc1 = captured_fc1.clone()
        initial_captured_output = captured_output.clone()

        x.copy_((-0.75 * x.float().flip(dims=(1,))).to(torch.bfloat16))
        graph_ids.copy_(
            torch.tensor(
                [[0, 1], [1, 0], [0, 1]],
                dtype=torch.int32,
                device=device,
            )
        )
        router_weights.copy_(
            torch.tensor(
                [[0.15, 0.85], [0.65, 0.35], [0.4, 0.6]],
                dtype=torch.float32,
                device=device,
            )
        )
        graph_activation.copy_(
            (-0.625 * independent_activation.flip(dims=(1,))).to(torch.bfloat16)
        )
        mutable_output_ids = torch.tensor(
            [[1, 0], [0, 1], [1, 0]],
            dtype=torch.int32,
            device=device,
        )
        mutable_reference_fc1, _, _, _ = _reference_adapter_stages(
            x,
            graph_ids,
            router_weights,
            w13_i16,
            w2_i16,
            gate_suh,
            up_suh,
            intermediate_rotations,
            down_svh,
            mutable_output_ids,
        )
        mutable_reference_routes = _reference_adapter_fc2(
            graph_activation,
            graph_ids,
            w2_i16,
            intermediate_rotations,
            down_svh,
            mutable_output_ids,
        )
        mutable_reference_output = (
            mutable_reference_routes.view(m, topk, hidden).float()
            * router_weights[:, :, None]
        ).sum(dim=1)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before_replay = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.max_memory_allocated(device) <= allocated_before_replay
        assert route_pack_calls == calls_before + 1

        mutable_fc1_f32 = mutable_reference_fc1.float()
        captured_fc1_relative_error = (
            captured_fc1.float() - mutable_fc1_f32
        ).norm() / mutable_fc1_f32.norm().clamp_min(1.0e-9)
        assert float(captured_fc1_relative_error) <= 2.5e-2
        assert not torch.allclose(
            captured_fc1,
            initial_captured_fc1,
            rtol=1.0e-2,
            atol=1.0e-2,
        )
        assert torch.allclose(
            captured_routes,
            mutable_reference_routes,
            rtol=3.0e-2,
            atol=3.0e-2,
        )
        exact_replay_output = (
            captured_routes.view(m, topk, hidden).float() * router_weights[:, :, None]
        ).sum(dim=1)
        assert torch.allclose(
            captured_output,
            exact_replay_output,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        assert torch.allclose(
            captured_output,
            mutable_reference_output,
            rtol=3.0e-2,
            atol=3.0e-2,
        )
        assert not torch.allclose(
            captured_output,
            initial_captured_output,
            rtol=1.0e-2,
            atol=1.0e-2,
        )
    assert binding.transformed_activation.data_ptr() == transformed_ptr
    assert binding.intermediate_cache2.data_ptr() == activation_ptr


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_adapter_route_map_drives_pack_and_sum_with_smaller_route_domain() -> None:
    torch.manual_seed(20260729)
    device = torch.device("cuda", torch.cuda.current_device())
    local_experts, route_experts = 4, 2
    hidden = intermediate = 128
    topk = 2
    bits = 3
    tile_config = (64, 128, 64, 128)
    w13_i16 = torch.randint(
        -32768,
        32767,
        (
            2,
            local_experts,
            hidden // 16,
            intermediate // 16,
            16 * bits,
        ),
        dtype=torch.int16,
        device=device,
    )
    w2_i16 = torch.randint(
        -32768,
        32767,
        (
            local_experts,
            intermediate // 16,
            hidden // 16,
            16 * bits,
        ),
        dtype=torch.int16,
        device=device,
    )

    def scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.875 + 0.25 * torch.rand(shape, device=device)).to(torch.float16)

    gate_suh = scales((local_experts, hidden)).contiguous()
    up_suh = scales((local_experts, hidden)).contiguous()
    intermediate_rotations = scales((local_experts, 3 * intermediate)).contiguous()
    down_svh = scales((local_experts, hidden)).contiguous()
    down_svh[2].fill_(0.625)
    down_svh[3].fill_(1.375)
    weights = trellis_moe.prepare_weights(
        w13_i16,
        w2_i16,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        codebook="mcg",
        mcg=0xCBAC1FED,
        tile_config=tile_config,
    )
    plan = trellis_moe.plan(
        trellis_moe.Caps(
            max_tokens=1,
            num_topk=topk,
            num_experts=local_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            route_num_experts=route_experts,
            block_size_m=8,
            trellis_bits=bits,
            tile_config=tile_config,
            input_dtype=torch.bfloat16,
            device=device,
            adapter_aware=True,
        )
    )
    assert plan._routing_workspace_experts == local_experts
    scratch_spec = plan.scratch_specs()[0]
    x_values = torch.linspace(
        -0.875,
        0.875,
        steps=hidden,
        dtype=torch.float32,
        device=device,
    ).view(1, hidden)
    x = x_values.to(torch.bfloat16)
    local_ids = torch.tensor([[2, 3]], dtype=torch.int32, device=device)
    global_ids = torch.tensor([[0, 1]], dtype=torch.int64, device=device)
    route_map = torch.tensor([2, 3], dtype=torch.int32, device=device)
    output_map = torch.tensor([3, 2], dtype=torch.int32, device=device)
    output_local_ids = torch.tensor([[3, 2]], dtype=torch.int32, device=device)
    router_weights = torch.tensor(
        [[0.25, 0.75]],
        dtype=torch.float32,
        device=device,
    )
    activation = (
        torch.linspace(
            -0.875,
            0.625,
            steps=topk * intermediate,
            dtype=torch.float32,
            device=device,
        )
        .view(topk, intermediate)
        .to(torch.bfloat16)
    )

    def execute(
        ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        output_expert_map: torch.Tensor | None = None,
    ) -> tuple[
        trellis_moe.Binding,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        scratch = torch.empty(
            scratch_spec.shape,
            dtype=scratch_spec.dtype,
            device=scratch_spec.device,
        )
        binding = trellis_moe.bind(
            plan,
            scratch=scratch,
            a=x,
            weights=weights,
            topk_weights=router_weights,
            topk_ids=ids,
            route_expert_map=expert_map,
            output_expert_map=output_expert_map,
        )
        fc1_output = trellis_moe.run_fc1(binding).clone()
        logical_activation = trellis_moe.activation_output(binding)
        logical_activation.copy_(activation)
        route_output = trellis_moe.run_fc2(binding, logical_activation)
        output = trellis_moe.run_sum(binding, route_output)
        return binding, scratch, fc1_output, route_output, output

    (
        identity,
        identity_scratch,
        identity_fc1,
        identity_routes,
        identity_output,
    ) = execute(local_ids, None)
    (
        mapped,
        mapped_scratch,
        mapped_fc1,
        mapped_routes,
        mapped_output,
    ) = execute(global_ids, route_map)
    (
        swapped,
        swapped_scratch,
        swapped_fc1,
        swapped_routes,
        swapped_output,
    ) = execute(global_ids, route_map, output_map)
    reference_routes = _reference_adapter_fc2(
        activation,
        local_ids,
        w2_i16,
        intermediate_rotations,
        down_svh,
    )
    swapped_reference_routes = _reference_adapter_fc2(
        activation,
        local_ids,
        w2_i16,
        intermediate_rotations,
        down_svh,
        output_local_ids,
    )
    reference_output = (
        reference_routes.view(1, topk, hidden).float() * router_weights[:, :, None]
    ).sum(dim=1)
    swapped_reference_output = (
        swapped_reference_routes.view(1, topk, hidden).float()
        * router_weights[:, :, None]
    ).sum(dim=1)
    torch.cuda.synchronize(device)

    assert (
        len(
            {
                identity_scratch.data_ptr(),
                mapped_scratch.data_ptr(),
                swapped_scratch.data_ptr(),
            }
        )
        == 3
    )
    assert identity.sum_expert_map is None
    assert not identity.topk_sum_launch.use_expert_map
    assert identity.adapter_sum_launch is plan.adapter_sum_launch(
        torch.int32,
        mapped=False,
    )
    assert not identity.adapter_sum_launch.use_expert_map
    assert mapped.output_expert_map is None
    assert mapped.sum_expert_map is route_map
    assert mapped.sum_expert_map.data_ptr() == route_map.data_ptr()
    assert swapped.output_expert_map is output_map
    assert swapped.sum_expert_map is output_map
    assert swapped.sum_expert_map.data_ptr() == output_map.data_ptr()
    assert mapped.topk_sum_launch.use_expert_map
    assert mapped.adapter_sum_launch is plan.adapter_sum_launch(
        torch.int64,
        mapped=True,
    )
    assert mapped.adapter_sum_launch.use_expert_map
    assert identity.expert_counts.numel() == local_experts
    assert identity.expert_offsets.numel() == local_experts + 1
    assert mapped.block_expert_ids[:2].tolist() == [2, 3]
    assert mapped.output_expert_ids is not None
    assert swapped.output_expert_ids is not None
    assert mapped.output_expert_ids[:topk].tolist() == [2, 3]
    assert swapped.output_expert_ids[:topk].tolist() == [3, 2]
    assert int(identity.packed_route_count.item()) == 16
    assert int(mapped.packed_route_count.item()) == 16
    assert int(swapped.packed_route_count.item()) == 16
    assert torch.allclose(
        mapped_fc1,
        identity_fc1,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    assert torch.allclose(
        swapped_fc1,
        mapped_fc1,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    assert torch.allclose(
        identity_routes,
        reference_routes,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.allclose(
        mapped_routes,
        reference_routes,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.allclose(
        swapped_routes,
        swapped_reference_routes,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert not torch.allclose(
        swapped_routes,
        mapped_routes,
        rtol=5.0e-2,
        atol=5.0e-2,
    )
    for actual_routes, actual_output in (
        (identity_routes, identity_output),
        (mapped_routes, mapped_output),
        (swapped_routes, swapped_output),
    ):
        exact_output = (
            actual_routes.view(1, topk, hidden).float() * router_weights[:, :, None]
        ).sum(dim=1)
        assert torch.allclose(
            actual_output,
            exact_output,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
    assert torch.allclose(
        identity_output,
        reference_output,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.allclose(
        mapped_output,
        reference_output,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.allclose(
        swapped_output,
        swapped_reference_output,
        rtol=3.0e-2,
        atol=3.0e-2,
    )
    assert torch.allclose(
        mapped_output,
        identity_output,
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    # With no LoRA delta, the staged BF16 boundary remains numerically
    # equivalent to the monolithic full-rotation path even when both maps are
    # valid but deliberately select opposite local experts for down_svh.
    natural_scratch = torch.empty(
        scratch_spec.shape,
        dtype=scratch_spec.dtype,
        device=scratch_spec.device,
    )
    natural_binding = trellis_moe.bind(
        plan,
        scratch=natural_scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=global_ids,
        route_expert_map=route_map,
        output_expert_map=output_map,
    )
    natural_fc1 = trellis_moe.run_fc1(natural_binding)
    natural_gate, natural_up = natural_fc1.split(intermediate, dim=1)
    natural_activation = trellis_moe.activation_output(natural_binding)
    natural_activation.copy_(
        (torch.nn.functional.silu(natural_gate.float()) * natural_up.float()).to(
            torch.bfloat16
        )
    )
    natural_routes = trellis_moe.run_fc2(natural_binding, natural_activation)
    natural_staged_output = trellis_moe.run_sum(
        natural_binding,
        natural_routes,
    ).clone()
    monolithic_scratch = torch.empty(
        scratch_spec.shape,
        dtype=scratch_spec.dtype,
        device=scratch_spec.device,
    )
    monolithic_binding = trellis_moe.bind(
        plan,
        scratch=monolithic_scratch,
        a=x,
        weights=weights,
        topk_weights=router_weights,
        topk_ids=global_ids,
        route_expert_map=route_map,
        output_expert_map=output_map,
    )
    monolithic_output = monolithic_binding.run().clone()
    torch.cuda.synchronize(device)
    assert monolithic_binding.block_expert_ids[:topk].tolist() == [2, 3]
    assert int(monolithic_binding.packed_route_count.item()) == 16
    staged_vs_monolithic = (
        natural_staged_output - monolithic_output
    ).norm() / monolithic_output.norm().clamp_min(1.0e-9)
    staged_monolithic_cosine = torch.nn.functional.cosine_similarity(
        natural_staged_output.flatten(),
        monolithic_output.flatten(),
        dim=0,
    )
    assert float(staged_vs_monolithic) <= 3.0e-2
    assert float(staged_monolithic_cosine) >= 0.999

    # Map values are not scanned on the host. Device-side local bounds reject
    # the invalid row without touching its weights or including it in the sum.
    invalid_route_map = torch.tensor(
        [2, local_experts],
        dtype=torch.int32,
        device=device,
    )
    (
        invalid_binding,
        _,
        invalid_fc1,
        invalid_routes,
        invalid_output,
    ) = execute(global_ids, invalid_route_map)
    assert invalid_binding.output_expert_ids is not None
    assert invalid_binding.output_expert_ids[:topk].tolist() == [2, -1]
    assert torch.count_nonzero(invalid_fc1[1]) == 0
    assert torch.count_nonzero(invalid_routes[1]) == 0
    invalid_exact_output = (
        invalid_routes.view(1, topk, hidden).float() * router_weights[:, :, None]
    ).sum(dim=1)
    assert torch.allclose(
        invalid_output,
        invalid_exact_output,
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    invalid_output_map = torch.tensor(
        [3, local_experts],
        dtype=torch.int32,
        device=device,
    )
    (
        invalid_output_binding,
        _,
        invalid_output_fc1,
        invalid_output_routes,
        invalid_mapped_output,
    ) = execute(global_ids, route_map, invalid_output_map)
    assert invalid_output_binding.output_expert_ids is not None
    assert invalid_output_binding.output_expert_ids[:topk].tolist() == [3, -1]
    assert torch.count_nonzero(invalid_output_fc1[1]) > 0
    assert torch.count_nonzero(invalid_output_routes[1]) == 0
    invalid_output_exact = (
        invalid_output_routes.view(1, topk, hidden).float() * router_weights[:, :, None]
    ).sum(dim=1)
    assert torch.allclose(
        invalid_mapped_output,
        invalid_output_exact,
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    # Both values narrow to local id 1 if an int64 route is truncated before
    # its raw-domain check. Identity and mapped staging must instead produce no
    # base route, and adapter-logical sum must reject even an injected nonzero
    # caller delta for those invalid raw ids.
    overflow_ids = torch.tensor(
        [[2**32 + 1, -(2**32) + 1]],
        dtype=torch.int64,
        device=device,
    )

    def execute_overflow(
        expert_map: torch.Tensor | None,
        output_expert_map: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        overflow_scratch = torch.empty(
            scratch_spec.shape,
            dtype=scratch_spec.dtype,
            device=scratch_spec.device,
        )
        overflow_binding = trellis_moe.bind(
            plan,
            scratch=overflow_scratch,
            a=x,
            weights=weights,
            topk_weights=router_weights,
            topk_ids=overflow_ids,
            route_expert_map=expert_map,
            output_expert_map=output_expert_map,
        )
        overflow_fc1 = trellis_moe.run_fc1(overflow_binding).clone()
        overflow_activation = trellis_moe.activation_output(overflow_binding)
        overflow_activation.copy_(activation)
        overflow_routes = trellis_moe.run_fc2(
            overflow_binding,
            overflow_activation,
        )
        overflow_base_routes = overflow_routes.clone()
        overflow_routes.copy_(
            torch.linspace(
                -1.0,
                1.0,
                steps=topk * hidden,
                dtype=torch.float32,
                device=device,
            ).view(topk, hidden)
        )
        overflow_output = trellis_moe.run_sum(
            overflow_binding,
            overflow_routes,
        ).clone()
        assert overflow_binding.output_expert_ids is not None
        return (
            overflow_binding.output_expert_ids[:topk].clone(),
            overflow_fc1,
            overflow_base_routes,
            overflow_output,
        )

    for expert_map, selected_output_map in (
        (None, None),
        (route_map, output_map),
    ):
        (
            overflow_output_ids,
            overflow_fc1,
            overflow_base_routes,
            overflow_output,
        ) = execute_overflow(expert_map, selected_output_map)
        assert overflow_output_ids.tolist() == [-1, -1]
        assert torch.count_nonzero(overflow_fc1) == 0
        assert torch.count_nonzero(overflow_base_routes) == 0
        assert torch.count_nonzero(overflow_output) == 0

        monolithic_overflow_scratch = torch.empty(
            scratch_spec.shape,
            dtype=scratch_spec.dtype,
            device=scratch_spec.device,
        )
        monolithic_overflow = trellis_moe.bind(
            plan,
            scratch=monolithic_overflow_scratch,
            a=x,
            weights=weights,
            topk_weights=router_weights,
            topk_ids=overflow_ids,
            route_expert_map=expert_map,
            output_expert_map=selected_output_map,
        )
        assert torch.count_nonzero(monolithic_overflow.run()) == 0
