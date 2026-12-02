"""VALIDATION ONLY: CPU oracle for absent A3 IndexerRegionScore.

This does not validate the original AscendC kernel. Keeps the FP8 cache and
scoring contract so the other real NPU operators can be exercised end to end.
"""
import torch


def decode_fp8(value):
    if value.dtype == torch.float8_e4m3fn:
        return value.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    return value.cpu().to(torch.float8_e4m3fn).float()


def indexer_score_topk(index_q, weights, mean_cache, block_table, cu_seq_lens,
                       actual_kv_lengths, *, max_region_len, topk,
                       region_size=8, head_scale=1.0):
    tokens, groups, heads, dim = index_q.shape
    ids = torch.full((groups, tokens, topk), -1, dtype=torch.int32)
    q = decode_fp8(index_q)
    w = weights.cpu().float()
    tables = block_table.cpu().long()
    cu = cu_seq_lens.cpu().tolist()
    lengths = actual_kv_lengths.cpu().tolist()
    page_size = mean_cache.shape[1]
    raw_cache = mean_cache.view(torch.uint8)
    for request, (start, end) in enumerate(zip(cu[:-1], cu[1:])):
        count = end - start
        if count == 0:
            continue
        context = lengths[request] - count
        regions = min(max_region_len, max(0, (lengths[request] - 1) // region_size))
        if regions == 0:
            continue
        logical = torch.arange(regions)
        pages = tables[request, logical // page_size]
        key_bytes = raw_cache[pages.to(raw_cache.device),
                              (logical % page_size).to(raw_cache.device), 0, :].cpu()
        keys = key_bytes.contiguous().view(torch.float8_e4m3fn).float()
        for lo in range(start, end, 32):
            hi = min(end, lo + 32)
            scores = (torch.matmul(q[lo:hi], keys.T).relu() *
                      w[lo:hi, :, :, None]).sum(dim=2) * head_scale
            for j in range(hi - lo):
                visible = min(regions, max(0, (context + lo - start + j) // region_size))
                take = min(topk, visible)
                if take:
                    selected = scores[j, :, :visible].argsort(
                        dim=-1, descending=True, stable=True)[:, :take]
                    ids[:, lo+j, :take] = selected.sort(dim=-1).values.int()
    return ids.reshape(groups*tokens, topk).to(index_q.device)
