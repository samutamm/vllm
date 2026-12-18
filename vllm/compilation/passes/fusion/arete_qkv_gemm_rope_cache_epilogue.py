# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Arete wiring qkv_gemm_rope_cache_epilogue (run gptoss120b-r2, candidate C21).

Gate: the environment variable VLLM_LITE_QKV_EPILOGUE_ROPE_CACHE (registered in
vllm/envs.py), default off; vLLM has no config field for it. The patched files
import this module only with the gate on: VllmConfig._set_compile_ranges, the
end of OAIAttention.__init__ and PostGradPassManager.configure.

A gpt-oss attention layer runs this chain before its attention op:

    qkv = rocm_unquantized_gemm(x, W, b)       # AITER Triton gemm_a16w16 here
    q, k, v = qkv.split(...)
    q, k = rotary_emb(positions, q, k)         # vllm_ir rotary_embedding, FP32 table
    q8 = attn.query_quant(q, attn._q_scale)    # AITER static per-tensor quant
    unified_kv_cache_update(k, v, layer)       # reshape_and_cache_flash, FP8

With the gate on, OAIAttention.forward calls one custom op for it,
vllm::arete_qkv_gemm_rope_cache_epilogue: AITER's gemm_a16w16_rope_cache,
which returns the FP8 Q and writes K and V into the cache, bit for bit what
the chain returns and writes wherever the chain's GEMM is gemm_a16w16. The
attention op then gets that Q, and the op's dependency token in place of
unified_kv_cache_update's.

Where the stock dispatch picks another GEMM (hipBLASLt above 2048 tokens for
this shape) the fused kernel is not bit-identical. A Python branch on the token
count would be traced once and baked into the graph, so the choice is made per
compile range, as vLLM bounds its own RoPE+KV-cache fusion:

1. compile_range_endpoint() adds, at config time, the largest count T* up to
   which the stock dispatch's use_aiter_triton_gemm holds for every count.
2. A post-grad pass, first in the pass list, puts the stock chain back in place
   of the op (the same stock ops, in the stock order) in every compile range
   holding a count the fused kernel does not serve.

The fused kernel's Triton variants are compiled through vLLM's JIT warm-up
registry (kernel_warmup, before CUDA-graph capture), so no call compiles one
inside a capture or mid-serving.
"""

import functools
import time
import weakref

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import _encode_layer_name

logger = init_logger(__name__)

OP_NAME = "arete_qkv_gemm_rope_cache_epilogue"
ARCHITECTURE = "GptOssForCausalLM"
KERNEL_MODULE = "aiter.ops.triton.gemm.basic.gemm_a16w16_rope_cache"

# Per process. fused_calls counts the op's eager calls that launched the fused
# kernel (a CUDA-graph replay is not a call); vLLM has no counter for it.
STATE: dict = {
    "marker_logged": False,
    "fused_calls": 0,
    "eager_fallback_calls": 0,
    "built": 0,
    "refused": [],
    "endpoint": None,
    "warm_keys": [],
    "warm_s": 0.0,
    "fallback_matches": [],
}

# Weak references to the OAIAttention modules the op serves: the warm-up runs
# the kernel on their weights, the fallback pass takes their shapes.
_MODULES: list = []
_KERNEL = None
_FUSED = None
_EAGER_WARNED = False


def _fused():
    global _FUSED
    if _FUSED is None:
        import importlib

        _FUSED = importlib.import_module(KERNEL_MODULE).gemm_a16w16_rope_cache
    return _FUSED


# ---------------------------------------------------------------- eligibility


def stock_selects_triton_gemm(n: int, m: int, k: int, dtype: torch.dtype) -> bool:
    """Whether rocm_unquantized_gemm_impl (model_executor/layers/utils.py) runs
    AITER's Triton gemm_a16w16 for a 2-D (n, k) activation with an (m, k)
    weight and an (m,) bias, both contiguous: its batch-invariant and
    wvSplitKrc branches not taken, then use_aiter_triton_gemm. The conditions
    are the impl's, on its own helpers; the dispatch test checks them against
    the impl's calls."""
    from vllm.model_executor.layers import utils as lu
    from vllm.platforms.rocm import on_gfx950
    from vllm.utils.platform_utils import num_compute_units

    if envs.VLLM_BATCH_INVARIANT:
        return False
    _, fits_wvsplitkrc = lu.wvsplitkrc_dispatch(n, k, m, num_compute_units())
    use_skinny_reduce_counting = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_gfx950()
        and dtype in (torch.float16, torch.bfloat16)
        and 10 <= n <= 128
        and k % 8 == 0
        and k > 512
        and m % 16 == 0
        and fits_wvsplitkrc
    )
    return not use_skinny_reduce_counting and lu.use_aiter_triton_gemm(n, m, k, dtype)


def fused_kernel_supports(
    n: int, num_heads: int, num_kv_heads: int, head_size: int, hidden_size: int
) -> bool:
    """Whether gemm_a16w16_rope_cache takes n tokens of this layer: its tile
    config is gemm_a16w16's tuned one (get_config refuses split-K) and the
    checks the wrapper raises on (gemm_a16w16_rope_cache.py, after get_config)."""
    import importlib

    get_config = importlib.import_module(KERNEL_MODULE).get_config
    N = (num_heads + 2 * num_kv_heads) * head_size
    rot = head_size // 2
    if head_size % 2:
        return False
    try:
        cfg = get_config(n, N, hidden_size)
    except ValueError:
        return False
    block_n = cfg["BLOCK_SIZE_N"]
    half = block_n // 2
    if half == 0 or block_n % 2 or N % block_n:
        return False
    return not (
        (num_heads * rot) % half
        or (num_kv_heads * rot) % half
        or (half < rot and rot % half)
    )


@functools.cache
def eligible(
    n: int, num_heads: int, num_kv_heads: int, head_size: int, hidden_size: int
) -> bool:
    """The fused op serves n tokens bit for bit: the stock chain's GEMM is
    gemm_a16w16, whose tile config the fused kernel takes."""
    N = (num_heads + 2 * num_kv_heads) * head_size
    return stock_selects_triton_gemm(
        n, N, hidden_size, torch.bfloat16
    ) and fused_kernel_supports(n, num_heads, num_kv_heads, head_size, hidden_size)


def range_eligible(start: int, end: int, shape: tuple) -> bool:
    return all(eligible(n, *shape) for n in range(start, end + 1))


def _shape(mod) -> tuple:
    attn = mod.attn
    return (
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_size,
        mod.qkv_proj.weight.shape[1],
    )


# ---------------------------------------------------------------- config time


def compile_range_endpoint(vllm_config, compile_range_end):
    """The compile-range endpoint the gate adds (VllmConfig._set_compile_ranges),
    or None. Config time, possibly in the API-server process: only the stock
    use_aiter_triton_gemm is evaluated (no HIP call); the CU-count branch of
    the stock dispatch and the kernel's own limits are checked per range, in
    the worker, by the fallback pass."""
    try:
        endpoint = _endpoint(vllm_config, compile_range_end)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "arete %s: no compile-range endpoint (%s: %s); the fused op is "
            "replaced by the stock chain in every range",
            OP_NAME,
            type(e).__name__,
            e,
        )
        return None
    STATE["endpoint"] = endpoint
    return endpoint


def _endpoint(vllm_config, compile_range_end):
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.layers.utils import use_aiter_triton_gemm

    mc = vllm_config.model_config
    if (
        compile_range_end is None
        or mc is None
        or ARCHITECTURE not in (getattr(mc, "architectures", None) or [])
        or vllm_config.compilation_config.mode != CompilationMode.VLLM_COMPILE
        or vllm_config.cache_config.cache_dtype not in ("fp8", "fp8_e4m3")
        or not isinstance(mc.dtype, torch.dtype)
    ):
        return None
    hf = mc.hf_text_config
    tp = vllm_config.parallel_config.tensor_parallel_size
    n_out = (hf.num_attention_heads + 2 * hf.num_key_value_heads) * hf.head_dim // tp
    t = 0
    while t < compile_range_end and use_aiter_triton_gemm(
        t + 1, n_out, hf.hidden_size, mc.dtype
    ):
        t += 1
    if t == 0 or t >= compile_range_end:
        return None
    logger.info(
        "arete %s: compile-range endpoint %d (the QKV GEMM is gemm_a16w16 "
        "up to %d tokens)",
        OP_NAME,
        t,
        t,
    )
    return t


# ---------------------------------------------------------------- model build


def _refusal(mod) -> str | None:
    """Why this OAIAttention keeps its stock forward, or None. Each condition
    is one the fused op's bit-identity with the stock chain rests on."""
    import torch._inductor.config as inductor_config

    from vllm.config import get_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import _USE_LAYERNAME
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionImpl,
    )

    vc = get_current_vllm_config()
    cc = vc.compilation_config
    if not current_platform.is_rocm():
        return "not ROCm"
    if cc.mode != CompilationMode.VLLM_COMPILE or (
        vc.model_config is not None and vc.model_config.enforce_eager
    ):
        return "compilation mode is not VLLM_COMPILE"
    if not _USE_LAYERNAME:
        return "VLLM_USE_LAYERNAME=0: the op would bake one layer name per graph"
    if envs.VLLM_BATCH_INVARIANT:
        return "VLLM_BATCH_INVARIANT"
    if cc.inductor_compile_config.get(
        "emulate_precision_casts", inductor_config.emulate_precision_casts
    ):
        return "Inductor emulate_precision_casts: the stock RoPE rounds its table"
    prio = list(vc.kernel_config.ir_op_priority.rotary_embedding or [])
    if prio[:1] != ["native"]:
        return f"RoPE IR priority {prio}, not the native lowering"

    rope = mod.rotary_emb
    if not (
        isinstance(rope, RotaryEmbedding)
        and type(rope).forward_native is RotaryEmbedding.forward_native
        and not (rope._enforce_enable or type(rope).enabled())
        and rope.is_neox_style
        and rope.rotary_dim == rope.head_size == mod.head_dim
        and rope.cos_sin_cache.dtype == torch.float32
        and rope.cos_sin_cache.dim() == 2
        and not rope.use_aiter
        and not rope.use_flashinfer
    ):
        return "RoPE is not the native NeoX full rotation on an FP32 table"

    qkv = mod.qkv_proj
    qm = qkv.quant_method
    if not (
        type(qm) is UnquantizedLinearMethod
        and qm._gemm_impl is rocm_unquantized_gemm
        and type(qkv).forward is ColumnParallelLinear.forward
        and qkv.bias is not None
        and not qkv.skip_bias_add
        and qkv.return_bias
        and (qkv.tp_size == 1 or not qkv.gather_output)
        and qkv.weight.dtype == torch.bfloat16
        and qkv.bias.dtype == torch.bfloat16
        and qkv.weight.dim() == 2
    ):
        return "qkv_proj is not an unquantized BF16 rocm_unquantized_gemm with bias"

    attn = mod.attn
    impl = attn.impl
    qq = attn.query_quant
    if not (
        type(attn).forward is Attention.forward
        and isinstance(impl, RocmAiterUnifiedAttentionImpl)
        and attn.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and current_platform.fp8_dtype() == torch.float8_e4m3fn
        and qq is not None
        and type(qq) is QuantFP8
        and qq.static
        and qq.group_shape.is_per_tensor()
        and qq.use_aiter
        and getattr(qq._forward_method, "__func__", None) is QuantFP8.forward_hip
        and attn._q_scale.numel() == 1
        and impl.supports_quant_query_input
        and not getattr(impl, "requires_unquantized_query", False)
        and not attn.attn_backend.forward_includes_kv_cache_update
        and attn.kv_sharing_target_layer_name is None
        and not attn.use_direct_call
        and not impl._shuffle_kv_layout
        and attn.attn_type == AttentionType.DECODER
        and attn.head_size == attn.head_size_v == mod.head_dim
        and attn.num_heads == mod.num_local_attention_heads
        and attn.num_kv_heads == mod.num_local_key_value_heads
        and qkv.weight.shape[0]
        == (attn.num_heads + 2 * attn.num_kv_heads) * mod.head_dim
    ):
        return (
            "attention is not ROCM_AITER_UNIFIED_ATTN decoder attention with an "
            "FP8 KV cache and AITER's static per-tensor FP8 query quant"
        )
    return None


def build(mod):
    """The forward OAIAttention runs with the gate on: forward_epilogue, or
    None (the stock forward) with the reason logged. Called at the end of
    OAIAttention.__init__, under the model's VllmConfig and the runner's JIT
    warm-up registry."""
    reason = _refusal(mod)
    if reason is not None:
        STATE["refused"].append(reason)
        logger.warning_once(
            "arete %s: OAIAttention keeps its stock forward: %s", OP_NAME, reason
        )
        return None
    from vllm.config import get_current_vllm_config

    cc = get_current_vllm_config().compilation_config
    ranges = [(r.start, r.end) for r in cc.get_compile_ranges()]
    ranges += [(s, s) for s in (cc.compile_sizes or []) if isinstance(s, int)]
    _register_op()
    _MODULES.append(weakref.ref(mod))
    STATE["built"] += 1
    _jit_kernel().register_warmup(shape=_shape(mod), ranges=tuple(ranges))
    return forward_epilogue


# ---------------------------------------------------------------- forward


def forward_epilogue(mod, hidden_states: torch.Tensor, positions: torch.Tensor):
    """OAIAttention.forward with the QKV projection, RoPE, Q quant and KV-cache
    write in one op; the attention op and o_proj as stock."""
    attn = mod.attn
    encoded = _encode_layer_name(attn.layer_name)
    q8, dep = torch.ops.vllm.arete_qkv_gemm_rope_cache_epilogue(
        hidden_states,
        mod.qkv_proj.weight,
        mod.qkv_proj.bias,
        positions,
        mod.rotary_emb.cos_sin_cache,
        attn._q_scale,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_size,
        encoded,
    )
    attn_output = attend_prequantized(attn, q8, dep, encoded, hidden_states.dtype)
    output, _ = mod.o_proj(attn_output)
    return output


def attend_prequantized(attn, q8, dep, encoded, out_dtype):
    """Attention.forward's opaque-op branch (layers/attention/attention.py,
    Attention.forward) for a query already quantized and K and V already in the
    cache: no query_quant, no unified_kv_cache_update, the op's dependency
    token in its place."""
    num_tokens = q8.shape[0]
    hidden_size = attn.num_heads * attn.head_size_v
    output = torch.empty((num_tokens, hidden_size), dtype=out_dtype, device=q8.device)
    query = q8.view(-1, attn.num_heads, attn.head_size)
    output = output.view(-1, attn.num_heads, attn.head_size_v)
    # The causal decoder forward of ROCM_AITER_UNIFIED_ATTN reads K and V from
    # the cache only (RocmAiterUnifiedAttentionImpl.forward); the op's schema
    # wants tensors, so it gets views of the query, which nothing reads.
    unread = query[:, : attn.num_kv_heads]
    torch.ops.vllm.unified_attention_with_output(
        query, unread, unread, output, encoded, kv_cache_dummy_dep=dep
    )
    return output.view(-1, hidden_size)


# ---------------------------------------------------------------- the op


@functools.cache
def _register_op() -> None:
    from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op

    def arete_qkv_gemm_rope_cache_epilogue_impl(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_scale: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        layer_name: LayerNameType,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _op_impl(
            x,
            weight,
            bias,
            positions,
            cos_sin_cache,
            q_scale,
            num_heads,
            num_kv_heads,
            head_size,
            layer_name,
        )

    def arete_qkv_gemm_rope_cache_epilogue_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_scale: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        layer_name: LayerNameType,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q8 = torch.empty(
            (x.shape[0], num_heads * head_size),
            dtype=torch.float8_e4m3fn,
            device=x.device,
        )
        return q8, torch.empty(0, device=x.device, dtype=x.dtype)

    direct_register_custom_op(
        op_name=OP_NAME,
        op_func=arete_qkv_gemm_rope_cache_epilogue_impl,
        mutates_args=[],
        fake_impl=arete_qkv_gemm_rope_cache_epilogue_fake,
    )


def _caches(layer, kv_cache, num_kv_heads: int, head_size: int, device):
    """The (key_cache, value_cache) views the kernel writes through: the
    layer's cache when allocated, else a one-block placeholder of the same
    layout (same strides, so the same Triton specialization) that an empty
    slot mapping never writes."""
    if isinstance(kv_cache, torch.Tensor) and kv_cache.dim() == 4 and kv_cache.numel():
        return layer.impl._split_kv_cache(kv_cache)
    from vllm.config import get_current_vllm_config_or_none

    vc = get_current_vllm_config_or_none()
    block_size = vc.cache_config.block_size if vc is not None else 16
    dummy = torch.zeros(
        (1, num_kv_heads, block_size, 2 * head_size), dtype=torch.uint8, device=device
    )
    return layer.impl._split_kv_cache(dummy)


def _op_impl(
    x,
    weight,
    bias,
    positions,
    cos_sin_cache,
    q_scale,
    num_heads,
    num_kv_heads,
    head_size,
    layer_name,
):
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import _resolve_layer_name

    _, layer, kv_cache, slots = get_attention_context(_resolve_layer_name(layer_name))
    num_tokens, hidden_size = x.shape
    if num_tokens == 0:
        q8 = torch.empty(
            (0, num_heads * head_size), dtype=torch.float8_e4m3fn, device=x.device
        )
        return q8, x.new_empty(0)
    args = (x, weight, bias, positions, cos_sin_cache, q_scale)
    heads = (num_heads, num_kv_heads, head_size)
    if not eligible(num_tokens, num_heads, num_kv_heads, head_size, hidden_size):
        return _stock_chain_eager(
            *args, *heads, layer, kv_cache, slots, f"{num_tokens} tokens not eligible"
        )
    if slots is not None:
        key_cache, value_cache = layer.impl._split_kv_cache(kv_cache)
        write_slots = slots
    else:
        key_cache, value_cache = _caches(
            layer, kv_cache, num_kv_heads, head_size, x.device
        )
        write_slots = torch.empty(0, dtype=torch.int64, device=x.device)
    try:
        q8 = _fused()(
            x,
            weight,
            bias,
            positions,
            cos_sin_cache,
            write_slots,
            key_cache,
            value_cache,
            q_scale,
            layer._k_scale,
            layer._v_scale,
            num_heads,
            num_kv_heads,
            head_size,
        )
    except ValueError as e:
        # The wrapper validates before it allocates or launches.
        return _stock_chain_eager(*args, *heads, layer, kv_cache, slots, str(e))
    STATE["fused_calls"] += 1
    if slots is not None and not STATE["marker_logged"]:
        STATE["marker_logged"] = True
        logger.warning("ARETE_ACTIVE qkv_gemm_rope_cache_epilogue-gptoss120b-r2-C21")
    return q8, x.new_empty(0)


def _stock_chain_eager(
    x,
    weight,
    bias,
    positions,
    cos_sin_cache,
    q_scale,
    num_heads,
    num_kv_heads,
    head_size,
    layer,
    kv_cache,
    slots,
    reason,
):
    """The stock chain, eagerly, from the stock callables, for a call the fused
    kernel refused. Its RoPE rounds the table to the query dtype as eager
    RotaryEmbedding does, so it is not bit-identical to the compiled chain:
    a call here is counted and warned about."""
    global _EAGER_WARNED
    from vllm import ir

    STATE["eager_fallback_calls"] += 1
    if not _EAGER_WARNED:
        _EAGER_WARNED = True
        logger.warning(
            "arete %s: the fused kernel refused a call (%s); the stock chain "
            "runs eagerly for it",
            OP_NAME,
            reason,
        )
    q_size, kv_size = num_heads * head_size, num_kv_heads * head_size
    qkv = torch.ops.vllm.rocm_unquantized_gemm(x, weight, bias)
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q, k = ir.ops.rotary_embedding(
        positions, q, k, head_size, cos_sin_cache.to(q.dtype), True
    )
    q8, _ = layer.query_quant(q, q_scale)
    if slots is not None:
        layer.impl.do_kv_cache_update(
            layer,
            k.view(-1, num_kv_heads, head_size),
            v.view(-1, num_kv_heads, head_size),
            kv_cache,
            slots,
        )
    return q8, x.new_empty(0)


# ---------------------------------------------------------------- warm-up


def _live_module(shape):
    for ref in _MODULES:
        mod = ref()
        if mod is not None and _shape(mod) == shape:
            return mod
    return None


def _warm(shape: tuple, m: int) -> bool:
    """One launch of the fused kernel at m tokens on a served layer's weights,
    zero activations and no slot, so it compiles the variant m selects and
    writes only its own scratch Q."""
    mod = _live_module(shape)
    if mod is None:
        return False
    num_heads, num_kv_heads, head_size, hidden_size = shape
    attn = mod.attn
    w = mod.qkv_proj.weight
    dev = w.device
    key_cache, value_cache = _caches(attn, attn.kv_cache, num_kv_heads, head_size, dev)
    _fused()(
        torch.zeros((m, hidden_size), dtype=w.dtype, device=dev),
        w,
        mod.qkv_proj.bias,
        torch.zeros(m, dtype=torch.int64, device=dev),
        mod.rotary_emb.cos_sin_cache,
        torch.empty(0, dtype=torch.int64, device=dev),
        key_cache,
        value_cache,
        attn._q_scale,
        attn._k_scale,
        attn._v_scale,
        num_heads,
        num_kv_heads,
        head_size,
    )
    return True


def _jit_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import importlib
    from dataclasses import dataclass

    from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

    class QkvGemmRopeCacheWarmup(VllmJitKernel):
        """Compiles every variant of _gemm_a16w16_rope_cache_kernel the served
        counts select: one launch per (tile config, EVEN_M), the kernel's
        constexprs (M and n_slots are do_not_specialize)."""

        @dataclass(frozen=True)
        class CompileKey:
            shape: tuple
            config: tuple
            even_m: bool
            m: int

        def get_warmup_keys(self, *, shape: tuple, ranges: tuple) -> list:
            get_config = importlib.import_module(KERNEL_MODULE).get_config
            num_heads, num_kv_heads, head_size, hidden_size = shape
            n_out = (num_heads + 2 * num_kv_heads) * head_size
            first: dict = {}
            for start, end in ranges:
                if not range_eligible(start, end, shape):
                    continue
                for m in range(start, end + 1):
                    cfg = get_config(m, n_out, hidden_size)
                    cls = (tuple(sorted(cfg.items())), m % cfg["BLOCK_SIZE_M"] == 0)
                    first.setdefault(cls, m)
            return [
                self.CompileKey(shape, config, even_m, m)
                for (config, even_m), m in first.items()
            ]

        def compile(self, compile_key) -> None:
            t0 = time.perf_counter()
            ok = _warm(compile_key.shape, compile_key.m)
            torch.accelerator.synchronize()
            STATE["warm_keys"].append(compile_key.m)
            STATE["warm_s"] += time.perf_counter() - t0
            self._compiled_cache[compile_key] = ok

    _KERNEL = QkvGemmRopeCacheWarmup()
    return _KERNEL


# ---------------------------------------------------------------- fallback pass


def _register_fallback(patterns, shape: tuple, layer_name: str) -> None:
    """Op -> the stock chain: rocm_unquantized_gemm, split, the RoPE IR op on
    the table cast to the query dtype (RotaryEmbedding.forward_native), AITER's
    static per-tensor quant as QuantFP8.forward_hip calls it, and
    unified_kv_cache_update on the K and V views Attention.forward makes."""
    import torch._inductor.pattern_matcher as pm
    from torch._inductor.fx_passes.post_grad import view_to_reshape

    from vllm.compilation.passes.fusion.matcher_utils import (
        MatcherQuantFP8,
        MatcherRotaryEmbedding,
    )
    from vllm.compilation.passes.fusion.rms_quant_fusion import (
        empty_bf16,
        empty_fp32,
        empty_i64,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
    )
    from vllm.utils.torch_utils import _encode_layer_name

    num_heads, num_kv_heads, head_size, hidden_size = shape
    q_size, kv_size = num_heads * head_size, num_kv_heads * head_size
    n_out = q_size + 2 * kv_size
    op = torch.ops.vllm.arete_qkv_gemm_rope_cache_epilogue.default
    rope = MatcherRotaryEmbedding(
        is_neox=True,
        head_size=head_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )
    quant = MatcherQuantFP8(kFp8StaticTensorSym, enabled=True, match_rocm_aiter=True)

    def pattern(x, weight, bias, positions, cos_sin_cache, q_scale, layer_name):
        out = op(
            x,
            weight,
            bias,
            positions,
            cos_sin_cache,
            q_scale,
            num_heads,
            num_kv_heads,
            head_size,
            layer_name,
        )
        return out[0], out[1]

    def replacement(x, weight, bias, positions, cos_sin_cache, q_scale, layer_name):
        qkv = torch.ops.vllm.rocm_unquantized_gemm.default(x, weight, bias)
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q, k = rope(positions, q, k, cos_sin_cache.to(q.device, dtype=q.dtype))
        q8, _ = quant(q, q_scale)
        dep = torch.ops.vllm.unified_kv_cache_update.default(
            k.view(-1, num_kv_heads, head_size),
            v.view(-1, num_kv_heads, head_size),
            layer_name,
        )
        return q8, dep

    def fwd_and_view_to_reshape(*args, **kwargs):
        gm = pm.fwd_only(*args, **kwargs)
        view_to_reshape(gm)
        return gm

    inputs = [
        empty_bf16(5, hidden_size),
        empty_bf16(n_out, hidden_size),
        empty_bf16(n_out),
        empty_i64(5),
        empty_fp32(4096, head_size),
        empty_fp32(()),
        _encode_layer_name(layer_name),
    ]
    pm.register_replacement(
        pattern, replacement, inputs, fwd_and_view_to_reshape, patterns
    )


def fallback_pass(config):
    """The post-grad pass PostGradPassManager.configure adds first with the gate
    on: in a compile range holding a count the fused kernel does not serve, it
    replaces the op by the stock chain."""
    _register_op()
    from torch._inductor.pattern_matcher import PatternMatcherPass

    from vllm.compilation.passes.inductor_pass import (
        enable_fake_mode,
        get_pass_context,
    )
    from vllm.compilation.passes.vllm_inductor_pass import (
        VllmInductorPass,
        VllmPatternMatcherPass,
    )

    class QkvEpilogueFallbackPass(VllmPatternMatcherPass):
        @enable_fake_mode
        def __init__(self, config) -> None:
            super().__init__(config)
            self.patterns = PatternMatcherPass(
                pass_name="arete_qkv_epilogue_fallback_pass"
            )
            self.shapes: list = []
            for ref in _MODULES:
                mod = ref()
                if mod is None or _shape(mod) in self.shapes:
                    continue
                self.shapes.append(_shape(mod))
                _register_fallback(self.patterns, _shape(mod), mod.attn.layer_name)
            self.dump_patterns(config, self.patterns)

        def is_applicable_for_range(self, compile_range) -> bool:
            return any(
                not range_eligible(compile_range.start, compile_range.end, s)
                for s in self.shapes
            )

        @VllmInductorPass.time_and_log
        def __call__(self, graph) -> None:
            self.matched_count = self.patterns.apply(graph)
            STATE["fallback_matches"].append(
                {
                    "range": str(get_pass_context().compile_range),
                    "matched": int(self.matched_count),
                }
            )

        def uuid(self) -> str:
            return VllmInductorPass.hash_source(
                _register_fallback, fallback_pass, str(sorted(self.shapes))
            )

    return QkvEpilogueFallbackPass(config)
