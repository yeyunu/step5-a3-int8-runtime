# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""End-to-end CPU tests for the Step5 KV cache materialization path:

plan (step5 cache_config) -> allocate (attn_utils._allocate_kv_cache) ->
reshape (attn_utils._reshape_kv_cache_v2) -> bind (patch_bind_kv_cache).
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
)

BLOCK = 128
MAIN_PAGE = 98304
SUMMARY_PAGE = 4096
# The CSA tail ring mirrors the main page class (96 KiB, capacity 96 rows).
RING_PAGE = MAIN_PAGE

L0 = "model.layers.0.self_attn"
L1 = "model.layers.1.self_attn"
L2 = "model.layers.2.self_attn"
RING = f"{L0}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


def _specs(summary_spec=None):
    main = FullAttentionSpec(block_size=BLOCK, num_kv_heads=4, head_size=48, head_size_v=48, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=4,
        head_size=48,
        head_size_v=48,
        dtype=torch.bfloat16,
        sliding_window=4096,
    )
    summary = summary_spec or FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.float8_e4m3fn
    )
    ring = CircularBufferSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=384,
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=1024,
    )
    return {
        L0: main,
        L2: main,
        L1: sliding,
        SUMMARY0: summary,
        SUMMARY2: summary,
        RING: ring,
    }


def _orig_groups(vllm_config, kv_cache_spec):
    full = [name for name, spec in kv_cache_spec.items() if type(spec) is FullAttentionSpec]
    sliding = [name for name, spec in kv_cache_spec.items() if isinstance(spec, SlidingWindowSpec)]
    groups = [KVCacheGroupSpec(full, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in full}))]
    groups.append(KVCacheGroupSpec(sliding, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in sliding})))
    return groups


def _plan(num_blocks: int = 3, summary_spec=None):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=8192,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=num_blocks,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        additional_config={},
        kv_transfer_config=None,
    )
    groups = get_step5_kv_cache_groups(vllm_config, _specs(summary_spec), _orig_groups)
    config = get_step5_kv_cache_config_from_groups(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=num_blocks,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        num_blocks=num_blocks,
    )
    return vllm_config, groups, config


def _allocate(config, vllm_config, monkeypatch):
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    backend = SimpleNamespace(full_cls_name=lambda: "step5-cache-test")
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: backend, num_heads=1)
        for group in config.kv_cache_groups
        for name in group.layer_names
    }
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    return attn_utils_v2._allocate_kv_cache(config, {}, torch.device("cpu"))


def _reshape(config, raw, monkeypatch):
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: {})
    backend = SimpleNamespace(
        get_kv_cache_shape=lambda num_blocks, block_size, heads, head_size, *a, **k: (
            2,
            num_blocks,
            block_size,
            heads,
            head_size,
        )
    )
    groups = [
        SimpleNamespace(
            kernel_block_size=None,
            kv_cache_group_id=index,
            kv_cache_spec=group.kv_cache_spec,
            layer_names=group.layer_names,
            backend=backend,
        )
        for index, group in enumerate(config.kv_cache_groups)
    ]
    return attn_utils_v2._reshape_kv_cache_v2(
        groups,
        raw,
        "auto",
        [BLOCK] * len(groups),
        {},
        config,
    )


def test_step5_allocation_uses_one_envelope_sized_backing(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    raw = _allocate(config, vllm_config, monkeypatch)

    # Every planned layer draws its view from the single envelope backing:
    # one distinct storage of num_blocks x envelope bytes.
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in raw.values()}
    assert set(storages.values()) == {config.num_blocks * get_step5_pool_bytes_per_block(groups)}


def test_step5_reshape_builds_typed_aux_views(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    raw = _allocate(config, vllm_config, monkeypatch)
    caches = _reshape(config, raw, monkeypatch)

    # Auxiliary layers get the typed page view: one page per block id.
    for aux, page_bytes, dtype in (
        (RING, RING_PAGE, torch.bfloat16),
        (SUMMARY0, SUMMARY_PAGE, torch.float8_e4m3fn),
        (SUMMARY2, SUMMARY_PAGE, torch.float8_e4m3fn),
    ):
        view = caches[aux]
        assert isinstance(view, torch.Tensor), aux
        assert view.dtype is dtype, aux
        assert view.element_size() * view.numel() == config.num_blocks * page_bytes, aux
        assert view.stride(0) * view.element_size() == page_bytes, aux
        assert view.shape[0] == config.num_blocks, aux

    # Main attention layers keep the Ascend per-layer (k, v) tuple layout
    # over one 96 KiB page per block id.
    for main in (L0, L2, L1):
        entry = caches[main]
        tensors = entry if isinstance(entry, tuple) else (entry,)
        assert all(isinstance(tensor, torch.Tensor) for tensor in tensors), main
        assert all(tensor.dtype is torch.bfloat16 for tensor in tensors), main
        assert sum(tensor.element_size() * tensor.numel() for tensor in tensors) == (config.num_blocks * MAIN_PAGE), (
            main
        )


def _summary_layer(monkeypatch, mode):
    import vllm_ascend.models.step5.sparse_attention as sparse_attention

    monkeypatch.setattr(
        sparse_attention, "get_current_hardware_profile", lambda: SimpleNamespace(step5_indexer_dtype=mode)
    )
    target = SimpleNamespace()
    layer = sparse_attention.AscendStep5SparseSummaryCacheLayer(
        prefix=SUMMARY0, target_impl=target, static_forward_context={}
    )
    spec = layer.get_kv_cache_spec(SimpleNamespace(cache_config=SimpleNamespace(block_size=BLOCK)))
    return layer, target, spec


@pytest.mark.parametrize(
    "mode,storage_dtype,summary_page", [("fp8", torch.uint8, SUMMARY_PAGE), ("bf16", torch.bfloat16, 2 * SUMMARY_PAGE)]
)
def test_step5_summary_real_spec_allocate_reshape_and_bind(monkeypatch, mode, storage_dtype, summary_page):
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    layer, target, spec = _summary_layer(monkeypatch, mode)
    assert spec.dtype == storage_dtype
    assert spec.head_size == 256 and spec.head_size_v == 0
    assert spec.tokens_per_state == 8 and spec.block_size == BLOCK
    assert spec.page_size_bytes == summary_page

    vllm_config, groups, config = _plan(num_blocks=3, summary_spec=spec)
    raw = _allocate(config, vllm_config, monkeypatch)
    caches = _reshape(config, raw, monkeypatch)
    cache = caches[SUMMARY0]
    assert cache.shape == (3, 1, BLOCK // 8, 256)
    assert cache.dtype == storage_dtype
    assert cache.stride(0) * cache.element_size() == summary_page
    bind_kv_cache_to_layers({SUMMARY0: cache}, {SUMMARY0: layer})

    mean = target.summary_cache.mean
    assert mean.shape == (3, BLOCK // 8, 256)
    assert mean.dtype == storage_dtype
    assert mean.data_ptr() == cache.data_ptr()
    assert mean.stride(0) == cache.stride(0)
    assert get_step5_pool_bytes_per_block(groups) == 2 * MAIN_PAGE + 2 * summary_page
    # Increasing summary precision must not alter the BF16 tail ring geometry.
    assert caches[RING].dtype == torch.bfloat16
    assert caches[RING].stride(0) * caches[RING].element_size() == RING_PAGE


@pytest.mark.parametrize("mode,storage_dtype", [("fp8", torch.uint8), ("bf16", torch.bfloat16)])
def test_step5_summary_strided_bind_and_scoring_view_preserve_payload(monkeypatch, mode, storage_dtype):
    from vllm_ascend.models.step5.sparse_attention import AscendStep5DSAImpl

    layer, target, _ = _summary_layer(monkeypatch, mode)
    backing = torch.full((3, 1, 19, 256), 7, dtype=storage_dtype)
    cache = backing[:, :, :16]
    layer.bind_kv_cache(cache)
    scored = AscendStep5DSAImpl._indexer_summary_cache(target)
    expected_dtype = torch.bfloat16 if mode == "bf16" else torch.float8_e4m3fn
    assert scored.dtype == expected_dtype
    assert scored.shape == (3, 16, 1, 256)
    assert scored.data_ptr() == cache.data_ptr()
    assert scored.stride(0) * scored.element_size() == cache.stride(0) * cache.element_size()
    assert torch.equal(scored.view(torch.uint8).reshape(3, -1), cache.view(torch.uint8).reshape(3, -1))
    assert torch.all(backing[:, :, 16:] == 7)


@pytest.mark.parametrize("mode,wrong_dtype", [("bf16", torch.uint8), ("fp8", torch.bfloat16)])
def test_step5_summary_bind_rejects_wrong_storage_dtype(monkeypatch, mode, wrong_dtype):
    layer, _, _ = _summary_layer(monkeypatch, mode)
    with pytest.raises(TypeError, match="Allocate the cache from this layer's KV cache spec"):
        layer.bind_kv_cache(torch.empty((3, 1, 16, 256), dtype=wrong_dtype))
