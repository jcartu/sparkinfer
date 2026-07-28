"""Implementation of the public planned full-rotation Trellis MoE op."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import prod

import torch

from ..._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from .._shared.kernels.w4a16.host import (
    W4A16BufferPlan,
    max_packed_route_slots,
    plan_w4a16_buffers,
)
from .._shared.kernels.w4a16.kernel import (
    W4A16FusedMoeCompileResult,
    W4A16TopKSumCompileResult,
    clear_w4a16_kernel_cache,
    compile_w4a16_fused_moe,
    compile_w4a16_topk_sum,
    launch_w4a16_adapter_logical_sum,
    launch_w4a16_trellis_adapter_phase,
    pack_topk_routes_by_expert,
    run_w4a16_moe,
)
from .._shared.kernels.w4a16.prepare import (
    PreparedNF3MoeWeights,
    _normalize_trellis256_codebook,
    prepare_trellis256_moe_weights,
)


_ALLOWED_BLOCK_M = (8, 16, 32, 48, 64)
_ALLOWED_BITS = (3, 4, 5, 6)
_DEFAULT_TILE_CONFIG = (64, 256, 64, 256)
_MCG_SENTINEL = 0xCBAC1FED
_ARENA_ALIGNMENT = 256


def _align_up(value: int, alignment: int = _ARENA_ALIGNMENT) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _normalize_tile_config(value: Sequence[int]) -> tuple[int, int, int, int]:
    if len(value) != 4:
        raise ValueError(
            "tile_config must be (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n)"
        )
    tile_config = tuple(int(item) for item in value)
    if any(item <= 0 or item % 16 != 0 for item in tile_config):
        raise ValueError(
            "every tile_config value must be a positive multiple of 16, got "
            f"{tile_config}"
        )
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = tile_config
    if fc1_tile_k * fc1_tile_n != fc2_tile_k * fc2_tile_n:
        raise ValueError(
            "FC1 and FC2 tile_config entries must select the same CTA thread count"
        )
    return tile_config


def _normalize_input_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            "Trellis MoE input_dtype must be torch.bfloat16 or torch.float16, "
            f"got {dtype}"
        )
    return dtype


def _input_dtype_name(dtype: torch.dtype) -> str:
    return "bf16" if dtype == torch.bfloat16 else "fp16"


def _resolve_cuda_device(device: torch.device | str | int) -> torch.device:
    if isinstance(device, int):
        result = torch.device("cuda", int(device))
    else:
        result = torch.device(device)
    if result.type != "cuda":
        raise ValueError(f"Trellis MoE requires a CUDA device, got {result}")
    if result.index is None and torch.cuda.is_available():
        result = torch.device("cuda", torch.cuda.current_device())
    return result


@dataclass(frozen=True, kw_only=True)
class TrellisMoECaps:
    """Fixed serving capacity and compile policy for one Trellis MoE shape."""

    max_tokens: int
    num_topk: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    device: torch.device | str | int
    input_dtype: torch.dtype = torch.bfloat16
    route_num_experts: int | None = None
    block_size_m: int = 8
    trellis_bits: int = 3
    tile_config: tuple[int, int, int, int] = _DEFAULT_TILE_CONFIG
    activation: str = "silu"
    fast_math: bool = True
    adapter_aware: bool = False

    def __post_init__(self) -> None:
        for name in (
            "max_tokens",
            "num_topk",
            "num_experts",
            "hidden_size",
            "intermediate_size",
        ):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)
        if self.hidden_size % 128 != 0 or self.intermediate_size % 128 != 0:
            raise ValueError(
                "full-rotation Trellis MoE requires hidden_size and "
                "intermediate_size divisible by 128"
            )
        object.__setattr__(self, "device", _resolve_cuda_device(self.device))
        object.__setattr__(
            self, "input_dtype", _normalize_input_dtype(self.input_dtype)
        )
        route_num_experts = (
            self.num_experts
            if self.route_num_experts is None
            else int(self.route_num_experts)
        )
        if route_num_experts <= 0:
            raise ValueError(
                f"route_num_experts must be positive, got {route_num_experts}"
            )
        if self.num_topk > route_num_experts:
            raise ValueError(
                f"num_topk={self.num_topk} exceeds route_num_experts={route_num_experts}"
            )
        object.__setattr__(self, "route_num_experts", route_num_experts)
        block_size_m = int(self.block_size_m)
        if block_size_m not in _ALLOWED_BLOCK_M:
            raise ValueError(
                f"block_size_m must be one of {_ALLOWED_BLOCK_M}, got {block_size_m}"
            )
        object.__setattr__(self, "block_size_m", block_size_m)
        trellis_bits = int(self.trellis_bits)
        if trellis_bits not in _ALLOWED_BITS:
            raise ValueError(
                f"trellis_bits must be one of {_ALLOWED_BITS}, got {trellis_bits}"
            )
        object.__setattr__(self, "trellis_bits", trellis_bits)
        tile_config = _normalize_tile_config(self.tile_config)
        fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = tile_config
        if self.hidden_size % fc1_tile_k != 0:
            raise ValueError("hidden_size must be divisible by FC1 tile K")
        if self.intermediate_size % fc1_tile_n != 0:
            raise ValueError(
                "projection-major intermediate_size must be divisible by FC1 tile N"
            )
        if self.intermediate_size % fc2_tile_k != 0:
            raise ValueError("intermediate_size must be divisible by FC2 tile K")
        if self.hidden_size % fc2_tile_n != 0:
            raise ValueError("hidden_size must be divisible by FC2 tile N")
        object.__setattr__(self, "tile_config", tile_config)
        if str(self.activation).strip().lower() != "silu":
            raise ValueError("the validated full-rotation Trellis recipe requires silu")
        object.__setattr__(self, "activation", "silu")
        object.__setattr__(self, "fast_math", bool(self.fast_math))
        object.__setattr__(self, "adapter_aware", bool(self.adapter_aware))
        if self.adapter_aware and self.input_dtype != torch.bfloat16:
            raise TypeError(
                "adapter-aware Trellis MoE requires BF16 caller activations"
            )

    @property
    def is_gated(self) -> bool:
        return True


@dataclass(frozen=True, eq=False)
class TrellisMoEWeights:
    """Zero-copy native tensors and persistent full-rotation tables."""

    w13: torch.Tensor
    w2: torch.Tensor
    gate_suh: torch.Tensor
    up_suh: torch.Tensor
    intermediate_rotations: torch.Tensor
    down_svh: torch.Tensor
    hidden_size: int
    intermediate_size: int
    num_experts: int
    trellis_bits: int
    tile_config: tuple[int, int, int, int]
    device: torch.device
    _prepared: PreparedNF3MoeWeights = field(repr=False)


@dataclass(frozen=True)
class _ArenaViewSpec:
    name: str
    offset_bytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return int(prod(self.shape)) * _dtype_nbytes(self.dtype)


@dataclass(frozen=True)
class _ArenaLayout:
    nbytes: int
    views: tuple[_ArenaViewSpec, ...]

    def materialize(self, scratch: torch.Tensor) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for spec in self.views:
            raw = scratch.narrow(0, spec.offset_bytes, spec.nbytes)
            result[spec.name] = raw.view(spec.dtype).view(spec.shape)
        return result


def _make_arena_layout(
    caps: TrellisMoECaps,
    buffers: W4A16BufferPlan,
    *,
    sms: int,
) -> _ArenaLayout:
    assert caps.route_num_experts is not None
    routing_experts = max(caps.num_experts, caps.route_num_experts)
    specs = (
        (
            "intermediate_cache13",
            (buffers.intermediate_cache13_elements,),
            torch.float16,
        ),
        ("intermediate_cache2", (buffers.intermediate_cache2_elements,), torch.float16),
        ("output", (caps.max_tokens, caps.hidden_size), torch.float32),
        ("fc1_c_tmp", (buffers.fc1_c_tmp_elements,), torch.float32),
        ("fc2_c_tmp", (buffers.fc2_c_tmp_elements,), torch.float32),
        ("packed_route_indices", (buffers.route_slots,), torch.int32),
        ("block_expert_ids", (buffers.route_blocks,), torch.int32),
        ("packed_route_count", (1,), torch.int32),
        ("expert_offsets", (routing_experts + 1,), torch.int32),
        ("expert_counts", (routing_experts,), torch.int32),
        ("rotation_a_gate", (buffers.rotation_a_elements,), torch.float16),
        ("rotation_a_up", (buffers.rotation_a_elements,), torch.float16),
        ("kernel_workspace", (int(sms) * 4 + 2,), torch.int32),
    )
    if caps.adapter_aware:
        # ``intermediate_cache2`` remains the caller-visible BF16 activation so
        # W2 LoRA can read it after base FC2. The distinct transformed operand
        # therefore costs exactly 2 * capacity_routes * intermediate_size bytes.
        logical_stride = max(2 * caps.intermediate_size, caps.hidden_size)
        specs += (
            (
                "output_expert_ids",
                (caps.max_tokens * caps.num_topk,),
                torch.int32,
            ),
            (
                "transformed_activation",
                (buffers.intermediate_cache2_elements,),
                torch.float16,
            ),
            (
                "logical_io",
                (caps.max_tokens * caps.num_topk, logical_stride),
                torch.bfloat16,
            ),
        )
    cursor = 0
    views: list[_ArenaViewSpec] = []
    for name, shape, dtype in specs:
        cursor = _align_up(cursor, max(_ARENA_ALIGNMENT, _dtype_nbytes(dtype)))
        spec = _ArenaViewSpec(
            name=name,
            offset_bytes=cursor,
            shape=tuple(int(dim) for dim in shape),
            dtype=dtype,
        )
        views.append(spec)
        cursor += spec.nbytes
    return _ArenaLayout(nbytes=max(_align_up(cursor), 1), views=tuple(views))


@dataclass(frozen=True)
class TrellisMoEPlan:
    """Compiled launches and byte-arena layout for one fixed capacity."""

    caps: TrellisMoECaps
    buffer_plan: W4A16BufferPlan
    fused_launch: W4A16FusedMoeCompileResult = field(repr=False)
    identity_sums: tuple[W4A16TopKSumCompileResult, ...] = field(repr=False)
    mapped_sums: tuple[W4A16TopKSumCompileResult, ...] = field(repr=False)
    fc1_launch: W4A16FusedMoeCompileResult | None = field(repr=False)
    fc2_launch: W4A16FusedMoeCompileResult | None = field(repr=False)
    adapter_identity_sums: tuple[W4A16TopKSumCompileResult, ...] = field(repr=False)
    adapter_mapped_sums: tuple[W4A16TopKSumCompileResult, ...] = field(repr=False)
    _sms: int = field(repr=False)
    _max_shared_mem: int = field(repr=False)
    _routing_workspace_experts: int = field(repr=False)
    _arena_layout: _ArenaLayout = field(repr=False)
    _scratch_specs: tuple[ScratchBufferSpec, ...] = field(repr=False)

    @property
    def scratch_nbytes(self) -> int:
        return self._arena_layout.nbytes

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def bind(self, **kwargs) -> "TrellisMoEBinding":
        return bind_trellis_moe(self, **kwargs)

    def topk_sum_launch(
        self, ids_dtype: torch.dtype, *, mapped: bool
    ) -> W4A16TopKSumCompileResult:
        launches = self.mapped_sums if mapped else self.identity_sums
        for launch in launches:
            if launch.route_ids_dtype == ids_dtype:
                return launch
        raise TypeError(f"Trellis MoE does not have a top-k sum for {ids_dtype}")

    def adapter_sum_launch(
        self, ids_dtype: torch.dtype, *, mapped: bool
    ) -> W4A16TopKSumCompileResult:
        if not self.caps.adapter_aware:
            raise RuntimeError("adapter stage APIs require Caps(adapter_aware=True)")
        launches = self.adapter_mapped_sums if mapped else self.adapter_identity_sums
        for launch in launches:
            if launch.route_ids_dtype == ids_dtype:
                return launch
        raise TypeError(
            f"adapter-aware Trellis MoE does not have a top-k sum for {ids_dtype}"
        )


_STAGE_EMPTY = 0
_STAGE_FC1 = 1
_STAGE_FC2 = 2
_STAGE_SUM = 3


@dataclass
class _TrellisStageState:
    phase: int = _STAGE_EMPTY


@dataclass(frozen=True, kw_only=True)
class TrellisMoEBinding:
    """Stable tensor views for one launch; safe to retain across graph replay."""

    plan: TrellisMoEPlan
    weights: TrellisMoEWeights
    a: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    output: torch.Tensor
    route_expert_map: torch.Tensor | None
    output_expert_map: torch.Tensor | None
    sum_expert_map: torch.Tensor | None
    prepared: PreparedNF3MoeWeights = field(repr=False)
    intermediate_cache13: torch.Tensor = field(repr=False)
    intermediate_cache2: torch.Tensor = field(repr=False)
    fc1_c_tmp: torch.Tensor = field(repr=False)
    fc2_c_tmp: torch.Tensor = field(repr=False)
    packed_route_indices: torch.Tensor = field(repr=False)
    block_expert_ids: torch.Tensor = field(repr=False)
    packed_route_count: torch.Tensor = field(repr=False)
    output_expert_ids: torch.Tensor | None = field(repr=False)
    expert_offsets: torch.Tensor = field(repr=False)
    expert_counts: torch.Tensor = field(repr=False)
    rotation_a_gate: torch.Tensor = field(repr=False)
    rotation_a_up: torch.Tensor = field(repr=False)
    topk_sum_launch: W4A16TopKSumCompileResult = field(repr=False)
    adapter_sum_launch: W4A16TopKSumCompileResult | None = field(repr=False)
    fc1_launch: W4A16FusedMoeCompileResult | None = field(repr=False)
    fc2_launch: W4A16FusedMoeCompileResult | None = field(repr=False)
    logical_io: torch.Tensor | None = field(repr=False)
    logical_activation: torch.Tensor | None = field(repr=False)
    transformed_activation: torch.Tensor | None = field(repr=False)
    logical_fc1_output: torch.Tensor | None = field(repr=False)
    logical_fc2_output: torch.Tensor | None = field(repr=False)
    _scratch_storage: torch.Tensor = field(repr=False)
    _arena_output: torch.Tensor = field(repr=False)
    _stage_state: _TrellisStageState = field(repr=False)

    def run(self) -> torch.Tensor:
        return run_trellis_moe(binding=self)

    def run_fc1(self) -> torch.Tensor:
        return run_trellis_moe_fc1(binding=self)

    def activation_output(self) -> torch.Tensor:
        return trellis_moe_activation_output(binding=self)

    def run_fc2(self, activated: torch.Tensor) -> torch.Tensor:
        return run_trellis_moe_fc2(binding=self, activated=activated)

    def run_sum(self, route_output: torch.Tensor) -> torch.Tensor:
        return run_trellis_moe_sum(binding=self, route_output=route_output)


def _validate_native_trellis_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    prefix_shape: tuple[int, ...],
    bits: int,
    device: torch.device,
) -> None:
    if tensor.dtype == torch.int16:
        tail = 16 * int(bits)
    elif tensor.dtype == torch.int32:
        tail = 8 * int(bits)
    else:
        raise TypeError(
            f"{name} must be the native int16 tensor or byte-identical int32 view"
        )
    expected_shape = prefix_shape + (tail,)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape} for {tensor.dtype}, "
            f"got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_rotation_table(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    device: torch.device,
) -> None:
    if tensor.dtype != torch.float16:
        raise TypeError(f"{name} must be torch.float16, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_mcg(codebook: str | int, mcg: torch.Tensor | int | None) -> None:
    normalized = _normalize_trellis256_codebook(codebook)
    if normalized != "mcg":
        raise NotImplementedError(
            "the production Trellis MoE decoder accepts only the MCG codebook"
        )
    if mcg is None:
        return
    if isinstance(mcg, torch.Tensor):
        if mcg.numel() != 1 or mcg.dtype not in (torch.int32, torch.uint32):
            raise ValueError("mcg must be a scalar int32/uint32 tensor")
        marker = int(mcg.item()) & 0xFFFFFFFF
    else:
        marker = int(mcg) & 0xFFFFFFFF
    if marker != _MCG_SENTINEL:
        raise ValueError(
            f"unexpected MCG marker {marker:#010x}; expected {_MCG_SENTINEL:#010x}"
        )


def prepare_trellis_moe_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    codebook: str | int = "mcg",
    mcg: torch.Tensor | int | None = None,
    tile_config: tuple[int, int, int, int] = _DEFAULT_TILE_CONFIG,
    dummy_scale: torch.Tensor | None = None,
) -> TrellisMoEWeights:
    """Validate and wrap projection-major native EXL3 tensors without copying."""
    _validate_mcg(codebook, mcg)
    tile_config = _normalize_tile_config(tile_config)
    if w13.ndim != 5 or int(w13.shape[0]) != 2:
        raise ValueError(
            "w13 must be projection-major [2,E,H/16,I/16,16*bits] int16 "
            "or the byte-identical [...,8*bits] int32 view"
        )
    if w2.ndim != 4:
        raise ValueError(
            "w2 must be [E,I/16,H/16,16*bits] int16 or the byte-identical "
            "[...,8*bits] int32 view"
        )
    num_experts = int(w13.shape[1])
    hidden_size = int(w13.shape[2]) * 16
    intermediate_size = int(w13.shape[3]) * 16
    if tuple(w2.shape[:3]) != (
        num_experts,
        intermediate_size // 16,
        hidden_size // 16,
    ):
        raise ValueError(
            "w2 geometry does not match projection-major w13: "
            f"got {tuple(w2.shape[:3])}"
        )
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            "full-rotation Trellis weights require hidden and intermediate "
            "dimensions divisible by 128"
        )
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = tile_config
    if (
        hidden_size % fc1_tile_k != 0
        or intermediate_size % fc1_tile_n != 0
        or intermediate_size % fc2_tile_k != 0
        or hidden_size % fc2_tile_n != 0
    ):
        raise ValueError(
            f"tile_config={tile_config} does not divide H={hidden_size}, "
            f"I={intermediate_size}"
        )
    device = w13.device
    if w2.device != device:
        raise ValueError("w13 and w2 must be on the same device")
    _validate_rotation_table(
        "gate_suh", gate_suh, shape=(num_experts, hidden_size), device=device
    )
    _validate_rotation_table(
        "up_suh", up_suh, shape=(num_experts, hidden_size), device=device
    )
    _validate_rotation_table(
        "intermediate_rotations",
        intermediate_rotations,
        shape=(num_experts, 3 * intermediate_size),
        device=device,
    )
    _validate_rotation_table(
        "down_svh", down_svh, shape=(num_experts, hidden_size), device=device
    )
    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        activation="silu",
        params_dtype=torch.float16,
        fc1_tile_n=fc1_tile_n,
        fc2_tile_n=fc2_tile_n,
        w13_layout="trellis3_t256_proj",
        codebook=codebook,
        dummy_scale=dummy_scale,
        gate_suh=gate_suh,
        up_suh=up_suh,
    )
    if prepared.trellis_codebook != "mcg":
        raise RuntimeError("Trellis preparation did not preserve the MCG contract")
    if (
        prepared.w13.data_ptr() != w13.data_ptr()
        or prepared.w2.data_ptr() != w2.data_ptr()
    ):
        raise RuntimeError("Trellis preparation unexpectedly copied native weights")
    return TrellisMoEWeights(
        w13=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        trellis_bits=int(prepared.trellis_bits),
        tile_config=tile_config,
        device=device,
        _prepared=prepared,
    )


def plan_trellis_moe(caps: TrellisMoECaps) -> TrellisMoEPlan:
    """Compile every launch and produce the fixed caller-scratch layout."""
    if not isinstance(caps, TrellisMoECaps):
        raise TypeError("caps must be a TrellisMoECaps")
    device = _resolve_cuda_device(caps.device)
    if device.index is None:
        raise RuntimeError("CUDA must be available before planning Trellis MoE")
    if device != caps.device:
        caps = replace(caps, device=device)
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        sms = int(props.multi_processor_count)
        max_shared_mem = int(getattr(props, "shared_memory_per_block_optin", 101_376))
        routing_workspace_experts = max(
            caps.num_experts,
            int(caps.route_num_experts),
        )
        buffer_plan = plan_w4a16_buffers(
            caps,
            m=caps.max_tokens,
            topk=caps.num_topk,
            route_num_experts=routing_workspace_experts,
            sms=sms,
            full_rotation=True,
            block_size_m=caps.block_size_m,
        )
        route_slots = max_packed_route_slots(
            caps.max_tokens * caps.num_topk,
            caps.block_size_m,
            routing_workspace_experts,
        )
        max_m_blocks = (route_slots + caps.block_size_m - 1) // caps.block_size_m
        fused_launch = compile_w4a16_fused_moe(
            size_m=caps.max_tokens,
            hidden_size=caps.hidden_size,
            intermediate_size=caps.intermediate_size,
            num_experts=caps.num_experts,
            top_k=caps.num_topk,
            activation=caps.activation,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=caps.block_size_m,
            max_m_blocks=max_m_blocks,
            element_dtype="fp16",
            fast_math=caps.fast_math,
            sms=sms,
            max_shared_mem=max_shared_mem,
            weight_layout="trellis3_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis3_t256_proj",
            trellis_bits=caps.trellis_bits,
            force_tile_config=caps.tile_config,
            intermediate_rotation=True,
            full_rotation=True,
            rotation_input_dtype=_input_dtype_name(caps.input_dtype),
        )
        identity_sums = tuple(
            compile_w4a16_topk_sum(
                m=caps.max_tokens,
                topk=caps.num_topk,
                hidden_size=caps.hidden_size,
                element_dtype="fp16",
                full_rotation=True,
                num_experts=caps.num_experts,
                route_num_experts=0,
                route_ids_dtype=ids_dtype,
                use_expert_map=False,
            )
            for ids_dtype in (torch.int32, torch.int64)
        )
        mapped_sums = tuple(
            compile_w4a16_topk_sum(
                m=caps.max_tokens,
                topk=caps.num_topk,
                hidden_size=caps.hidden_size,
                element_dtype="fp16",
                full_rotation=True,
                num_experts=caps.num_experts,
                route_num_experts=caps.route_num_experts,
                route_ids_dtype=ids_dtype,
                use_expert_map=True,
            )
            for ids_dtype in (torch.int32, torch.int64)
        )
        fc1_launch: W4A16FusedMoeCompileResult | None = None
        fc2_launch: W4A16FusedMoeCompileResult | None = None
        adapter_identity_sums: tuple[W4A16TopKSumCompileResult, ...] = ()
        adapter_mapped_sums: tuple[W4A16TopKSumCompileResult, ...] = ()
        if caps.adapter_aware:
            phase_kwargs = dict(
                size_m=caps.max_tokens,
                hidden_size=caps.hidden_size,
                intermediate_size=caps.intermediate_size,
                num_experts=caps.num_experts,
                top_k=caps.num_topk,
                activation=caps.activation,
                apply_router_weight_on_input=False,
                zero_fc2_output=False,
                moe_block_size=caps.block_size_m,
                max_m_blocks=max_m_blocks,
                element_dtype="fp16",
                fast_math=caps.fast_math,
                sms=sms,
                max_shared_mem=max_shared_mem,
                weight_layout="trellis3_t256",
                scale_format="e4m3_k32",
                w13_layout="trellis3_t256_proj",
                trellis_bits=caps.trellis_bits,
                force_tile_config=caps.tile_config,
                intermediate_rotation=True,
                full_rotation=True,
                rotation_input_dtype="bf16",
            )
            fc1_launch = compile_w4a16_fused_moe(
                **phase_kwargs,
                adapter_phase=1,
            )
            fc2_launch = compile_w4a16_fused_moe(
                **phase_kwargs,
                adapter_phase=2,
            )
            logical_route_stride = caps.hidden_size
            adapter_identity_sums = tuple(
                compile_w4a16_topk_sum(
                    m=caps.max_tokens,
                    topk=caps.num_topk,
                    hidden_size=caps.hidden_size,
                    element_dtype="bf16",
                    full_rotation=False,
                    num_experts=caps.num_experts,
                    route_num_experts=0,
                    route_ids_dtype=ids_dtype,
                    use_expert_map=False,
                    adapter_logical=True,
                    logical_route_stride=logical_route_stride,
                )
                for ids_dtype in (torch.int32, torch.int64)
            )
            adapter_mapped_sums = tuple(
                compile_w4a16_topk_sum(
                    m=caps.max_tokens,
                    topk=caps.num_topk,
                    hidden_size=caps.hidden_size,
                    element_dtype="bf16",
                    full_rotation=False,
                    num_experts=caps.num_experts,
                    route_num_experts=caps.route_num_experts,
                    route_ids_dtype=ids_dtype,
                    use_expert_map=True,
                    adapter_logical=True,
                    logical_route_stride=logical_route_stride,
                )
                for ids_dtype in (torch.int32, torch.int64)
            )
    arena_layout = _make_arena_layout(caps, buffer_plan, sms=sms)
    specs = (
        scratch_buffer_spec(
            "trellis_moe",
            nbytes=arena_layout.nbytes,
            device=device,
        ),
    )
    return TrellisMoEPlan(
        caps=caps,
        buffer_plan=buffer_plan,
        fused_launch=fused_launch,
        identity_sums=identity_sums,
        mapped_sums=mapped_sums,
        fc1_launch=fc1_launch,
        fc2_launch=fc2_launch,
        adapter_identity_sums=adapter_identity_sums,
        adapter_mapped_sums=adapter_mapped_sums,
        _sms=sms,
        _max_shared_mem=max_shared_mem,
        _routing_workspace_experts=routing_workspace_experts,
        _arena_layout=arena_layout,
        _scratch_specs=specs,
    )


def _validate_runtime_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_expert_map(
    name: str,
    tensor: torch.Tensor | None,
    *,
    caps: TrellisMoECaps,
) -> None:
    if tensor is None:
        return
    assert caps.route_num_experts is not None
    _validate_runtime_tensor(
        name,
        tensor,
        shape=(caps.route_num_experts,),
        dtype=torch.int32,
        device=caps.device,
    )


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    return start, start + int(tensor.numel()) * int(tensor.element_size())


def _ranges_overlap(
    left: tuple[int, int],
    right: tuple[int, int],
) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _validate_binding_aliases(
    *,
    scratch: torch.Tensor,
    arena_output: torch.Tensor,
    output: torch.Tensor,
    immutable: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    scratch_range = _tensor_byte_range(scratch)
    output_range = _tensor_byte_range(output)
    arena_output_range = _tensor_byte_range(arena_output)
    output_in_arena = (
        output_range[0] == arena_output_range[0]
        and output_range[1] <= arena_output_range[1]
    )
    if _ranges_overlap(output_range, scratch_range) and not output_in_arena:
        raise ValueError(
            "Trellis MoE output may only alias the arena's exact output view"
        )
    for name, tensor in immutable:
        if tensor is None:
            continue
        tensor_range = _tensor_byte_range(tensor)
        if _ranges_overlap(scratch_range, tensor_range):
            raise ValueError(f"Trellis MoE scratch overlaps immutable {name}")
        if _ranges_overlap(output_range, tensor_range):
            raise ValueError(f"Trellis MoE output overlaps immutable {name}")


def bind_trellis_moe(
    plan: TrellisMoEPlan,
    *,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    a: torch.Tensor,
    weights: TrellisMoEWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    route_expert_map: torch.Tensor | None = None,
    output_expert_map: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> TrellisMoEBinding:
    """Bind runtime tensors by carving views from ``scratch`` only."""
    if not isinstance(plan, TrellisMoEPlan):
        raise TypeError("plan must come from trellis_moe.plan")
    if not isinstance(weights, TrellisMoEWeights):
        raise TypeError("weights must come from trellis_moe.prepare_weights")
    caps = plan.caps
    if (
        weights.hidden_size != caps.hidden_size
        or weights.intermediate_size != caps.intermediate_size
        or weights.num_experts != caps.num_experts
        or weights.trellis_bits != caps.trellis_bits
        or weights.tile_config != caps.tile_config
        or weights.device != caps.device
    ):
        raise ValueError("weights do not match the Trellis MoE plan")
    if a.ndim != 2:
        raise ValueError(f"a must be rank 2, got shape {tuple(a.shape)}")
    tokens = int(a.shape[0])
    if tokens < 1 or tokens > caps.max_tokens:
        raise ValueError(
            f"input tokens must be in [1, {caps.max_tokens}], got {tokens}"
        )
    _validate_runtime_tensor(
        "a",
        a,
        shape=(tokens, caps.hidden_size),
        dtype=caps.input_dtype,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "topk_weights",
        topk_weights,
        shape=(tokens, caps.num_topk),
        dtype=torch.float32,
        device=caps.device,
    )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be torch.int32 or torch.int64")
    _validate_runtime_tensor(
        "topk_ids",
        topk_ids,
        shape=(tokens, caps.num_topk),
        dtype=topk_ids.dtype,
        device=caps.device,
    )
    _validate_expert_map(
        "route_expert_map",
        route_expert_map,
        caps=caps,
    )
    _validate_expert_map(
        "output_expert_map",
        output_expert_map,
        caps=caps,
    )
    sum_expert_map = (
        output_expert_map if output_expert_map is not None else route_expert_map
    )

    scratch_storage = scratch_tensor(scratch, plan._scratch_specs, owner="Trellis MoE")
    if int(scratch_storage.data_ptr()) % _ARENA_ALIGNMENT != 0:
        raise ValueError(f"Trellis MoE scratch must be {_ARENA_ALIGNMENT}-byte aligned")
    views = plan._arena_layout.materialize(scratch_storage)
    if output is None:
        output_view = views["output"][:tokens]
    else:
        if output.ndim != 2 or tuple(output.shape) not in (
            (tokens, caps.hidden_size),
            (caps.max_tokens, caps.hidden_size),
        ):
            raise ValueError(
                "output must be the live or capacity FP32 view: expected "
                f"{(tokens, caps.hidden_size)} or {(caps.max_tokens, caps.hidden_size)}, "
                f"got {tuple(output.shape)}"
            )
        if output.dtype != torch.float32:
            raise TypeError(f"output must be torch.float32, got {output.dtype}")
        if output.device != caps.device or not output.is_contiguous():
            raise ValueError("output must be contiguous on the planned CUDA device")
        output_view = output[:tokens]
    _validate_binding_aliases(
        scratch=scratch_storage,
        arena_output=views["output"],
        output=output_view,
        immutable=(
            ("a", a),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("route_expert_map", route_expert_map),
            ("output_expert_map", output_expert_map),
            ("w13", weights.w13),
            ("w2", weights.w2),
            ("gate_suh", weights.gate_suh),
            ("up_suh", weights.up_suh),
            ("intermediate_rotations", weights.intermediate_rotations),
            ("down_svh", weights.down_svh),
            ("w13_scale", weights._prepared.w13_scale),
            ("w2_scale", weights._prepared.w2_scale),
            ("w13_global_scale", weights._prepared.w13_global_scale),
            ("w2_global_scale", weights._prepared.w2_global_scale),
        ),
    )
    views["kernel_workspace"].zero_()
    if caps.adapter_aware:
        views["packed_route_indices"].fill_(-1)
        views["block_expert_ids"].fill_(-1)
        views["output_expert_ids"].fill_(-1)
        views["packed_route_count"].zero_()
        views["expert_offsets"].zero_()
        views["expert_counts"].zero_()
    logical_io: torch.Tensor | None = None
    logical_activation: torch.Tensor | None = None
    transformed_activation: torch.Tensor | None = None
    logical_fc1_output: torch.Tensor | None = None
    logical_fc2_output: torch.Tensor | None = None
    if caps.adapter_aware:
        capacity_routes = caps.max_tokens * caps.num_topk
        live_routes = tokens * caps.num_topk
        logical_io = views["logical_io"]
        transformed_activation = views["transformed_activation"]
        logical_activation_capacity = (
            views["intermediate_cache2"]
            .view(torch.bfloat16)
            .view(capacity_routes, caps.intermediate_size)
        )
        logical_activation = logical_activation_capacity[:live_routes]
        logical_flat = logical_io.view(-1)
        logical_fc1_output = logical_flat[
            : live_routes * 2 * caps.intermediate_size
        ].view(live_routes, 2 * caps.intermediate_size)
        logical_fc2_output = logical_flat[: live_routes * caps.hidden_size].view(
            live_routes, caps.hidden_size
        )
    prepared = replace(weights._prepared, workspace=views["kernel_workspace"])
    return TrellisMoEBinding(
        plan=plan,
        weights=weights,
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output_view,
        route_expert_map=route_expert_map,
        output_expert_map=output_expert_map,
        sum_expert_map=sum_expert_map,
        prepared=prepared,
        intermediate_cache13=views["intermediate_cache13"],
        intermediate_cache2=views["intermediate_cache2"],
        fc1_c_tmp=views["fc1_c_tmp"],
        fc2_c_tmp=views["fc2_c_tmp"],
        packed_route_indices=views["packed_route_indices"],
        block_expert_ids=views["block_expert_ids"],
        packed_route_count=views["packed_route_count"],
        output_expert_ids=(views["output_expert_ids"] if caps.adapter_aware else None),
        expert_offsets=views["expert_offsets"],
        expert_counts=views["expert_counts"],
        rotation_a_gate=views["rotation_a_gate"],
        rotation_a_up=views["rotation_a_up"],
        topk_sum_launch=plan.topk_sum_launch(
            topk_ids.dtype, mapped=sum_expert_map is not None
        ),
        adapter_sum_launch=(
            plan.adapter_sum_launch(
                topk_ids.dtype,
                mapped=sum_expert_map is not None,
            )
            if caps.adapter_aware
            else None
        ),
        fc1_launch=plan.fc1_launch,
        fc2_launch=plan.fc2_launch,
        logical_io=logical_io,
        logical_activation=logical_activation,
        transformed_activation=transformed_activation,
        logical_fc1_output=logical_fc1_output,
        logical_fc2_output=logical_fc2_output,
        _scratch_storage=scratch_storage,
        _arena_output=views["output"],
        _stage_state=_TrellisStageState(),
    )


def run_trellis_moe(*, binding: TrellisMoEBinding) -> torch.Tensor:
    """Run the preplanned full-rotation path into ``binding.output``."""
    if not isinstance(binding, TrellisMoEBinding):
        raise TypeError("binding must come from trellis_moe.bind")
    caps = binding.plan.caps
    return run_w4a16_moe(
        binding.a,
        binding.prepared,
        binding.topk_weights,
        binding.topk_ids,
        activation=caps.activation,
        intermediate_cache13=binding.intermediate_cache13,
        intermediate_cache2=binding.intermediate_cache2,
        output=binding.output,
        fc1_c_tmp=binding.fc1_c_tmp,
        fc2_c_tmp=binding.fc2_c_tmp,
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        packed_route_count=binding.packed_route_count,
        expert_offsets=binding.expert_offsets,
        expert_counts=binding.expert_counts,
        expert_map=binding.route_expert_map,
        output_expert_map=binding.output_expert_map,
        apply_router_weight_on_input=False,
        fast_math=caps.fast_math,
        fused_launch=binding.plan.fused_launch,
        topk_sum_launch=binding.topk_sum_launch,
        intermediate_rotation_scales=binding.weights.intermediate_rotations,
        full_rotation=True,
        suh_gate_table=binding.weights.gate_suh,
        suh_up_table=binding.weights.up_suh,
        svh_table=binding.weights.down_svh,
        rotation_a_gate=binding.rotation_a_gate,
        rotation_a_up=binding.rotation_a_up,
    )


def _require_adapter_binding(binding: TrellisMoEBinding) -> TrellisMoECaps:
    if not isinstance(binding, TrellisMoEBinding):
        raise TypeError("binding must come from trellis_moe.bind")
    caps = binding.plan.caps
    if not caps.adapter_aware:
        raise RuntimeError("stage APIs require Caps(adapter_aware=True)")
    if (
        binding.fc1_launch is None
        or binding.fc2_launch is None
        or binding.adapter_sum_launch is None
        or binding.transformed_activation is None
        or binding.logical_io is None
        or binding.logical_activation is None
        or binding.logical_fc1_output is None
        or binding.logical_fc2_output is None
        or binding.output_expert_ids is None
    ):
        raise RuntimeError(
            "adapter-aware Trellis binding is missing preplanned storage"
        )
    if binding.a.ndim != 2:
        raise ValueError("bound activation must remain rank 2")
    tokens = int(binding.a.shape[0])
    if tokens < 1 or tokens > caps.max_tokens:
        raise ValueError("bound activation exceeds planned token capacity")
    _validate_runtime_tensor(
        "a",
        binding.a,
        shape=(tokens, caps.hidden_size),
        dtype=torch.bfloat16,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "topk_weights",
        binding.topk_weights,
        shape=(tokens, caps.num_topk),
        dtype=torch.float32,
        device=caps.device,
    )
    if binding.topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must remain torch.int32 or torch.int64")
    _validate_runtime_tensor(
        "topk_ids",
        binding.topk_ids,
        shape=(tokens, caps.num_topk),
        dtype=binding.topk_ids.dtype,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "output",
        binding.output,
        shape=(tokens, caps.hidden_size),
        dtype=torch.float32,
        device=caps.device,
    )
    _validate_expert_map("route_expert_map", binding.route_expert_map, caps=caps)
    _validate_expert_map("output_expert_map", binding.output_expert_map, caps=caps)
    expected_sum_map = (
        binding.output_expert_map
        if binding.output_expert_map is not None
        else binding.route_expert_map
    )
    if expected_sum_map is None:
        if binding.sum_expert_map is not None:
            raise ValueError("bound sum_expert_map diverged from identity routing")
    elif binding.sum_expert_map is None or int(
        binding.sum_expert_map.data_ptr()
    ) != int(expected_sum_map.data_ptr()):
        raise ValueError("bound sum_expert_map diverged from the selected map")
    _validate_native_trellis_tensor(
        "w13",
        binding.weights.w13,
        prefix_shape=(
            2,
            caps.num_experts,
            caps.hidden_size // 16,
            caps.intermediate_size // 16,
        ),
        bits=caps.trellis_bits,
        device=caps.device,
    )
    _validate_native_trellis_tensor(
        "w2",
        binding.weights.w2,
        prefix_shape=(
            caps.num_experts,
            caps.intermediate_size // 16,
            caps.hidden_size // 16,
        ),
        bits=caps.trellis_bits,
        device=caps.device,
    )
    for name, table, shape in (
        ("gate_suh", binding.weights.gate_suh, (caps.num_experts, caps.hidden_size)),
        ("up_suh", binding.weights.up_suh, (caps.num_experts, caps.hidden_size)),
        (
            "intermediate_rotations",
            binding.weights.intermediate_rotations,
            (caps.num_experts, 3 * caps.intermediate_size),
        ),
        ("down_svh", binding.weights.down_svh, (caps.num_experts, caps.hidden_size)),
    ):
        _validate_rotation_table(
            name,
            table,
            shape=shape,
            device=caps.device,
        )
    capacity_routes = caps.max_tokens * caps.num_topk
    buffers = binding.plan.buffer_plan
    for name, tensor, shape, dtype in (
        (
            "intermediate_cache13",
            binding.intermediate_cache13,
            (buffers.intermediate_cache13_elements,),
            torch.float16,
        ),
        ("fc1_c_tmp", binding.fc1_c_tmp, (buffers.fc1_c_tmp_elements,), torch.float32),
        ("fc2_c_tmp", binding.fc2_c_tmp, (buffers.fc2_c_tmp_elements,), torch.float32),
        (
            "packed_route_indices",
            binding.packed_route_indices,
            (buffers.route_slots,),
            torch.int32,
        ),
        (
            "block_expert_ids",
            binding.block_expert_ids,
            (buffers.route_blocks,),
            torch.int32,
        ),
        (
            "output_expert_ids",
            binding.output_expert_ids,
            (capacity_routes,),
            torch.int32,
        ),
        ("packed_route_count", binding.packed_route_count, (1,), torch.int32),
        (
            "expert_offsets",
            binding.expert_offsets,
            (binding.plan._routing_workspace_experts + 1,),
            torch.int32,
        ),
        (
            "expert_counts",
            binding.expert_counts,
            (binding.plan._routing_workspace_experts,),
            torch.int32,
        ),
        (
            "rotation_a_gate",
            binding.rotation_a_gate,
            (buffers.rotation_a_elements,),
            torch.float16,
        ),
        (
            "rotation_a_up",
            binding.rotation_a_up,
            (buffers.rotation_a_elements,),
            torch.float16,
        ),
        (
            "kernel_workspace",
            binding.prepared.workspace,
            (binding.plan._sms * 4 + 2,),
            torch.int32,
        ),
    ):
        _validate_runtime_tensor(
            name,
            tensor,
            shape=shape,
            dtype=dtype,
            device=caps.device,
        )
    _validate_binding_aliases(
        scratch=binding._scratch_storage,
        arena_output=binding._arena_output,
        output=binding.output,
        immutable=(
            ("a", binding.a),
            ("topk_weights", binding.topk_weights),
            ("topk_ids", binding.topk_ids),
            ("route_expert_map", binding.route_expert_map),
            ("output_expert_map", binding.output_expert_map),
            ("w13", binding.weights.w13),
            ("w2", binding.weights.w2),
            ("gate_suh", binding.weights.gate_suh),
            ("up_suh", binding.weights.up_suh),
            ("intermediate_rotations", binding.weights.intermediate_rotations),
            ("down_svh", binding.weights.down_svh),
            ("w13_scale", binding.prepared.w13_scale),
            ("w2_scale", binding.prepared.w2_scale),
            ("w13_global_scale", binding.prepared.w13_global_scale),
            ("w2_global_scale", binding.prepared.w2_global_scale),
        ),
    )
    live_routes = int(binding.a.shape[0]) * caps.num_topk
    logical_stride = max(2 * caps.intermediate_size, caps.hidden_size)
    _validate_runtime_tensor(
        "logical_io",
        binding.logical_io,
        shape=(capacity_routes, logical_stride),
        dtype=torch.bfloat16,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "logical_activation",
        binding.logical_activation,
        shape=(live_routes, caps.intermediate_size),
        dtype=torch.bfloat16,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "intermediate_cache2",
        binding.intermediate_cache2,
        shape=(capacity_routes * caps.intermediate_size,),
        dtype=torch.float16,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "transformed_activation",
        binding.transformed_activation,
        shape=(capacity_routes * caps.intermediate_size,),
        dtype=torch.float16,
        device=caps.device,
    )
    if int(binding.logical_activation.data_ptr()) != int(
        binding.intermediate_cache2.data_ptr()
    ):
        raise ValueError(
            "logical activation must be the BF16 view over intermediate_cache2"
        )
    transformed_range = _tensor_byte_range(binding.transformed_activation)
    for name, tensor in (
        ("logical activation", binding.intermediate_cache2),
        ("logical I/O", binding.logical_io),
        ("transformed FC workspace", binding.intermediate_cache13),
    ):
        if _ranges_overlap(transformed_range, _tensor_byte_range(tensor)):
            raise ValueError(f"transformed_activation overlaps {name}")
    for name, tensor, width in (
        ("logical_fc1_output", binding.logical_fc1_output, 2 * caps.intermediate_size),
        ("logical_fc2_output", binding.logical_fc2_output, caps.hidden_size),
    ):
        if (
            tensor.dtype != torch.bfloat16
            or tensor.device != caps.device
            or tuple(tensor.shape) != (live_routes, width)
            or tuple(tensor.stride()) != (width, 1)
            or int(tensor.data_ptr()) != int(binding.logical_io.data_ptr())
        ):
            raise ValueError(f"{name} is not the preplanned logical arena view")
    if int(binding.fc1_launch.adapter_phase) != 1:
        raise RuntimeError("FC1 launch is not adapter phase 1")
    if int(binding.fc2_launch.adapter_phase) != 2:
        raise RuntimeError("FC2 launch is not adapter phase 2")
    if not binding.adapter_sum_launch.adapter_logical:
        raise RuntimeError("sum launch is not adapter-logical")
    if bool(binding.adapter_sum_launch.use_expert_map) != bool(
        binding.sum_expert_map is not None
    ):
        raise RuntimeError("sum launch specialization diverged from sum_expert_map")
    return caps


def _validate_preplanned_argument(
    name: str,
    tensor: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    if (
        tensor.dtype != expected.dtype
        or tensor.device != expected.device
        or tuple(tensor.shape) != tuple(expected.shape)
        or tuple(tensor.stride()) != tuple(expected.stride())
        or int(tensor.data_ptr()) != int(expected.data_ptr())
    ):
        raise ValueError(f"{name} must be the exact live view returned by this binding")


def _launch_adapter_phase(
    binding: TrellisMoEBinding,
    *,
    launch: W4A16FusedMoeCompileResult,
) -> None:
    assert binding.logical_activation is not None
    assert binding.logical_io is not None
    assert binding.transformed_activation is not None
    launch_w4a16_trellis_adapter_phase(
        a_input=binding.a,
        prepared=binding.prepared,
        intermediate_cache13=binding.intermediate_cache13,
        transformed_activation=binding.transformed_activation,
        logical_activation=binding.logical_activation,
        logical_io=binding.logical_io,
        fc1_c_tmp=binding.fc1_c_tmp,
        fc2_c_tmp=binding.fc2_c_tmp,
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        output_expert_ids=binding.output_expert_ids,
        packed_route_count=binding.packed_route_count,
        rotation_a_gate=binding.rotation_a_gate,
        rotation_a_up=binding.rotation_a_up,
        intermediate_rotations=binding.weights.intermediate_rotations,
        gate_suh=binding.weights.gate_suh,
        up_suh=binding.weights.up_suh,
        down_svh=binding.weights.down_svh,
        active_m=int(binding.a.shape[0]),
        launch=launch,
        sms=binding.plan._sms,
        max_shared_mem=binding.plan._max_shared_mem,
    )


def _require_stage(
    binding: TrellisMoEBinding,
    *,
    allowed: tuple[int, ...],
    operation: str,
) -> None:
    if binding._stage_state.phase not in allowed:
        names = {
            _STAGE_EMPTY: "new binding",
            _STAGE_FC1: "FC1 complete",
            _STAGE_FC2: "FC2 complete",
            _STAGE_SUM: "sum complete",
        }
        current = names.get(binding._stage_state.phase, "invalid state")
        raise RuntimeError(f"{operation} is out of order after {current}")


def run_trellis_moe_fc1(binding: TrellisMoEBinding) -> torch.Tensor:
    """Pack routes once, run base FC1, and expose logical gate/up BF16 rows."""
    caps = _require_adapter_binding(binding)
    assert caps.route_num_experts is not None
    assert binding.fc1_launch is not None
    assert binding.logical_fc1_output is not None
    _require_stage(
        binding,
        allowed=(_STAGE_EMPTY, _STAGE_SUM),
        operation="run_fc1",
    )
    # Unmapped ids already name local grouped experts. A route map instead
    # resolves the raw route-domain ids into that local grouping domain.
    pack_topk_routes_by_expert(
        binding.topk_ids,
        caps.block_size_m,
        caps.num_experts,
        expert_map=binding.route_expert_map,
        route_num_experts=(
            caps.route_num_experts
            if binding.route_expert_map is not None
            else caps.num_experts
        ),
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        packed_route_count=binding.packed_route_count,
        expert_offsets=binding.expert_offsets,
        expert_counts=binding.expert_counts,
        output_expert_map=binding.sum_expert_map,
        output_expert_ids=binding.output_expert_ids,
    )
    _launch_adapter_phase(binding, launch=binding.fc1_launch)
    binding._stage_state.phase = _STAGE_FC1
    return binding.logical_fc1_output


def trellis_moe_activation_output(binding: TrellisMoEBinding) -> torch.Tensor:
    """Return the BF16 activation destination, preserved through phase 2."""
    _require_adapter_binding(binding)
    _require_stage(
        binding,
        allowed=(_STAGE_FC1,),
        operation="activation_output",
    )
    assert binding.logical_activation is not None
    return binding.logical_activation


def run_trellis_moe_fc2(
    binding: TrellisMoEBinding,
    activated: torch.Tensor,
) -> torch.Tensor:
    """Consume logical BF16 activation and expose logical BF16 route outputs."""
    _require_adapter_binding(binding)
    assert binding.logical_activation is not None
    assert binding.logical_fc2_output is not None
    assert binding.fc2_launch is not None
    _require_stage(
        binding,
        allowed=(_STAGE_FC1,),
        operation="run_fc2",
    )
    _validate_preplanned_argument(
        "activated",
        activated,
        binding.logical_activation,
    )
    _launch_adapter_phase(binding, launch=binding.fc2_launch)
    binding._stage_state.phase = _STAGE_FC2
    return binding.logical_fc2_output


def run_trellis_moe_sum(
    binding: TrellisMoEBinding,
    route_output: torch.Tensor,
) -> torch.Tensor:
    """Weight logical base+LoRA route rows once and reduce into FP32 output."""
    _require_adapter_binding(binding)
    assert binding.logical_fc2_output is not None
    assert binding.adapter_sum_launch is not None
    _require_stage(
        binding,
        allowed=(_STAGE_FC2,),
        operation="run_sum",
    )
    _validate_preplanned_argument(
        "route_output",
        route_output,
        binding.logical_fc2_output,
    )
    expert_map = binding.sum_expert_map
    launch_w4a16_adapter_logical_sum(
        route_output=route_output,
        output=binding.output,
        topk_weights=binding.topk_weights,
        route_expert_ids=binding.topk_ids,
        expert_map=expert_map,
        active_m=int(binding.a.shape[0]),
        launch=binding.adapter_sum_launch,
    )
    binding._stage_state.phase = _STAGE_SUM
    return binding.output


def clear_trellis_moe_caches() -> None:
    """Clear the shared W4A16 compile caches used by this planned op."""
    clear_w4a16_kernel_cache()


__all__ = [
    "TrellisMoEBinding",
    "TrellisMoECaps",
    "TrellisMoEPlan",
    "TrellisMoEWeights",
    "bind_trellis_moe",
    "clear_trellis_moe_caches",
    "plan_trellis_moe",
    "prepare_trellis_moe_weights",
    "run_trellis_moe_fc1",
    "trellis_moe_activation_output",
    "run_trellis_moe_fc2",
    "run_trellis_moe_sum",
    "run_trellis_moe",
]
