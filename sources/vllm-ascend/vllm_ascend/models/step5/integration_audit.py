"""Opt-in synchronized kernel trace for reduced random model validation."""
import importlib
import inspect
import json
import os
from pathlib import Path
import time
import torch

MODULES = ['fused_add_rms_norm', 'fused_qknorm_rope', 'gated_scale',
           'indexer_qkz_norm_rope', 'summary_update']
KERNELS = {'_fused_add_rms_norm_cast_kernel', '_split_qkv_norm_rope_192_kernel',
           '_gated_scale_kernel', '_indexer_qkz_norm_rope_kernel',
           '_append_current_region_kernel', '_update_decode', '_update_verify',
           '_build_prefill_groups', '_update_prefill', '_write_ring'}
SEEN = set()

def record(event, **fields):
    folder = Path(os.environ['STEP5_AUDIT_DIR'])
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / f'worker-{os.getpid()}.jsonl').open('a') as f:
        f.write(json.dumps(dict(event=event, time=time.time(), pid=os.getpid(),
                               device=torch.npu.current_device() if event != 'audit_installed' else None, **fields))+'\n')

def phase():
    try:
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
        return 'request' if metadata is not None else 'profile'
    except AssertionError:
        return 'metadata_builder'

def close(actual, expected):
    a, b = actual.cpu().float(), expected.float()
    error = (a-b).abs()
    fraction = (error <= (1 + b.abs())/64).float().mean().item()
    maximum = error.max().item()
    assert fraction >= .99 and maximum <= 1, (fraction, maximum)
    return dict(fraction_within_tolerance=fraction, max_abs_error=maximum)

def oracle(name, b):
    if name == '_split_qkv_norm_rope_192_kernel':
        x = b['qkv_ptr'].cpu()
        nq, nk, d, r = b['NUM_Q_HEADS'], b['NUM_KV_HEADS'], 192, b['ROTARY_PAIRS']
        pos = b['positions_ptr'].cpu().long()
        cosine, sine = b['cos_ptr'].cpu()[pos].float()[:, None], b['sin_ptr'].cpu()[pos].float()[:, None]
        refs = []
        for offset, heads, weight in [(0,nq,b['q_weight_ptr']), (nq*d,nk,b['k_weight_ptr'])]:
            v = x[:,offset:offset+heads*d].float().reshape(-1,heads,d)
            v = (v*torch.rsqrt(v.square().mean(-1,keepdim=True)+b['EPS'])*
                 (weight.cpu().float()+b['NORM_WEIGHT_BIAS'])).bfloat16()
            vf = v.float()
            a, c = vf[...,:r], vf[...,r:2*r]
            refs.append(torch.cat(((a*cosine-c*sine).bfloat16(),
                                   (a*sine+c*cosine).bfloat16(),v[...,2*r:]),-1).reshape(x.shape[0],-1))
        value = x[:,(nq+nk)*d:(nq+2*nk)*d]
        def check():
            result = {'q':close(b['q_out_ptr'],refs[0]), 'k':close(b['k_out_ptr'],refs[1])}
            assert torch.equal(b['v_out_ptr'].cpu().reshape(value.shape),value)
            return result
        return check
    if name == '_fused_add_rms_norm_cast_kernel':
        x = b['x_ptr'].cpu().float()
        if b['HAS_RESIDUAL']:
            x = x + b['residual_ptr'].cpu().float()
        w = b['weight_ptr'].cpu().float() + int(b['ZERO_CENTERED'])
        ref = (x * torch.rsqrt(x.square().mean(-1, keepdim=True)+b['eps']) * w).bfloat16()
        def check():
            result = close(b['out_ptr'], ref)
            if b['HAS_RESIDUAL']:
                assert torch.equal(b['residual_out_ptr'].cpu(), x)
            return result
        return check
    if name == '_gated_scale_kernel':
        a, g = b['attn_ptr'], b['gate_base_ptr']
        heads, dim = b['NUM_HEADS'], b['HEAD_DIM']
        gate = g.as_strided((a.shape[0], heads), (b['gate_row_stride'], 1),
                            g.storage_offset()+b['gate_col_offset']).cpu().float()
        ref = (a.cpu().float().reshape(-1, heads, dim)*gate.sigmoid()[..., None]).reshape(a.shape).bfloat16()
        return lambda: close(b['out_ptr'], ref)
    if name == '_append_current_region_kernel':
        ids, positions = b['ids_ptr'].cpu(), b['positions_ptr'].cpu()
        wide = torch.full((ids.shape[0], ids.shape[1]+1), -1, dtype=torch.int32)
        wide[:, :-1] = ids
        count = (ids != -1).sum(-1)
        wide[torch.arange(ids.shape[0]), count] = (positions.repeat(ids.shape[0]//len(positions))//b['region_size']).int()
        def check():
            assert torch.equal(b['wide_ptr'].cpu().reshape(wide.shape), wide)
            assert torch.equal(b['counts_ptr'].cpu().reshape(-1), count+1)
            return dict(exact=True)
        return check
    if name == '_build_prefill_groups':
        slots, positions, owners, cu = [b[n].cpu() for n in
            ['slots_ptr','positions_ptr','owners_ptr','query_start_ptr']]
        rows = slots.numel()
        ref = torch.full((rows,10),-1,dtype=torch.int64)
        offset = torch.arange(8)
        for row in range(rows):
            owner, pos = int(owners[row]), int(positions[row])
            step = offset - pos%8
            candidates = row+step
            valid = ((row == int(cu[owner])) or pos%8 == 0) & (step >= 0) & (candidates < cu[owner+1])
            values = torch.where(valid,slots[candidates.clamp(0,rows-1)],-1)
            valid = valid & (values >= 0)
            first = torch.where(valid,offset,8).min()
            ref[row,0] = torch.where(valid,values//8,-1).max() if first < 8 else -1
            ref[row,1] = first
            ref[row,2:] = torch.where(valid,candidates,-1)
        def check():
            assert torch.equal(b['metadata_ptr'].cpu(),ref)
            return dict(exact=True)
        return check
    if name == '_write_ring':
        slots = b['ring_slots_ptr'].cpu().long()
        valid = slots >= 0
        selected = slots[valid]
        # Validate only touched rows; do not stage the full serving KV pool.
        assert selected.unique().numel() == selected.numel(), 'Ring write destinations overlap'
        key, z = b['key_ptr'].cpu(), b['z_ptr'].cpu()
        expected = torch.cat((key.reshape(key.shape[0],-1)[valid],
                              z.reshape(z.shape[0],-1)[valid]),-1).bfloat16()
        def check():
            ring = b['ring_ptr'].view(-1,b['RING_ROW_ELEMENTS'])
            actual = ring[selected.to(ring.device)].cpu()
            assert torch.equal(actual,expected)
            return dict(exact=True,touched_rows=selected.numel())
        return check
    return None

class AuditedKernel:
    def __init__(self, inner, name):
        self.inner, self.name = inner, name
    def __getattr__(self, key):
        return getattr(self.inner, key)
    def __getitem__(self, grid):
        invoke = self.inner[grid]
        def launch(*args, **kwargs):
            p = phase()
            tensors = [a for a in args if isinstance(a, torch.Tensor)]
            shapes = [list(a.shape) for a in tensors]
            key = (self.name, p, 'multi' if tensors and tensors[0].shape[0] > 4 else 'small')
            check = None
            if key not in SEEN:
                b = dict(zip(self.inner.arg_names, args))
                b.update(kwargs)
                check = oracle(self.name, b)
            record('kernel_start', kernel=self.name, phase=p, shapes=shapes)
            try:
                result = invoke(*args, **kwargs)
                torch.npu.synchronize()
                if check:
                    record('accuracy_ok', kernel=self.name, phase=p, **check())
                SEEN.add(key)
            except Exception as e:
                record('kernel_error', kernel=self.name, phase=p, error=repr(e))
                raise
            record('kernel_ok', kernel=self.name, phase=p, shapes=shapes)
            return result
        return launch

def install():
    for name in MODULES:
        module = importlib.import_module('vllm_ascend.ops.triton.step5.'+name)
        for attr in KERNELS:
            if hasattr(module, attr) and not isinstance(getattr(module, attr), AuditedKernel):
                setattr(module, attr, AuditedKernel(getattr(module, attr), attr))
    gbsa = importlib.import_module('cann_ops_transformer.ops.attention.generic_block_sparse_attention')
    original = gbsa.generic_block_sparse_attention
    if not getattr(original, '_step5_audited', False):
        def native_gbsa(*args, **kwargs):
            result = original(*args, **kwargs)
            torch.npu.synchronize()
            assert torch.isfinite(result[0]).all().item(), 'GBSA output is not finite'
            record('native_gbsa_ok', phase=phase(), query_shape=list(args[0].shape),
                   softmax_precision=kwargs.get('softmax_precision'))
            return result
        native_gbsa._step5_audited = True
        gbsa.generic_block_sparse_attention = native_gbsa
    record('audit_installed', reference_indexer=os.environ.get('STEP5_A3_INDEXER_REFERENCE'))
