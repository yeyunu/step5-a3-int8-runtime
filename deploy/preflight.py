"""Check build/runtime prerequisites and checkpoint headers, without inference."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import shutil
import struct
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {'torch': '2.10.0+cpu', 'torch-npu': '2.10.0.post7',
            'triton-ascend': '3.6.0.post2', 'transformers': '5.19.0',
            'ray': '2.48.0', 'cann-ops-transformer': '1.0.0'}


def check_shard(path, required):
    size = path.stat().st_size
    with path.open('rb') as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f'Truncated safetensors prefix: {path.name}')
        length = struct.unpack('<Q', prefix)[0]
        if not 2 <= length <= min(256 * 1024 * 1024, size - 8):
            raise ValueError(f'Invalid safetensors header size: {path.name}')
        header = json.loads(handle.read(length))
    width = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4,
             'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1, 'U16': 2, 'U32': 4, 'U64': 8}
    total = 0
    for name in required:
        if name not in header:
            raise ValueError(f'Index tensor missing from {path.name}: {name}')
        entry = header[name]
        start, end = entry['data_offsets']
        if not 0 <= start <= end <= size - 8 - length:
            raise ValueError(f'Truncated/out-of-bounds tensor in {path.name}: {name}')
        if entry['dtype'] not in width:
            raise ValueError(f'Unexpected dtype for BF16 checkpoint: {entry["dtype"]}')
        expected = math.prod(entry['shape']) * width[entry['dtype']]
        if end - start != expected:
            raise ValueError(f'Tensor size/shape mismatch: {name}')
        total += expected
    return {'file': path.name, 'bytes': size, 'indexed_tensor_bytes': total,
            'indexed_tensors': len(required), 'header_sha256': hashlib.sha256(
                json.dumps(header, sort_keys=True).encode()).hexdigest()}


def check_checkpoint(model):
    config = json.loads((model / 'config.json').read_text())
    text = config.get('text_config', config)
    if text.get('num_hidden_layers') != 92:
        raise ValueError('This gate requires the real 92-layer checkpoint, not the reduced model')
    if config.get('quantization_config') or text.get('quantization_config'):
        raise ValueError('Expected the unquantized BF16 checkpoint')
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        if not (model / name).is_file():
            raise ValueError(f'Missing {name}')
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    grouped = {}
    for name, shard in index['weight_map'].items():
        rel = Path(shard)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid shard path in index')
        grouped.setdefault(shard, []).append(name)
    if not grouped:
        raise ValueError('Empty safetensors weight index')
    shards = [check_shard(model / name, names) for name, names in sorted(grouped.items())]
    return {'layers': 92, 'indexed_shard_count': len(shards), 'shards': shards,
            'unindexed_safetensors': sorted(p.name for p in model.glob('*.safetensors') if p.name not in grouped),
            'scope': 'Header/index/bounds checks only; not a full payload checksum or model-quality test'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('build', 'runtime'), required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        report = {'stage': args.stage, 'python': sys.version, 'status': 'FAIL', 'checks': {}}
        try:
            versions = {name: importlib.metadata.version(name) for name in EXPECTED}
            report['checks']['packages'] = versions
            for name, expected in EXPECTED.items():
                if versions[name] != expected:
                    raise ValueError(f'{name}: expected {expected}, got {versions[name]}')
            if args.stage == 'build':
                for name in ('setuptools', 'setuptools-scm', 'setuptools-rust', 'pybind11', 'wheel'):
                    report['checks'][name] = importlib.metadata.version(name)
                for name in ('cmake', 'ninja', 'g++', 'git'):
                    location = shutil.which(name)
                    if location is None:
                        raise ValueError(f'Missing build tool: {name}')
                    report['checks'][name] = location
            else:
                for name, directory in (('vllm', 'vllm'), ('vllm_ascend', 'vllm-ascend')):
                    module = importlib.import_module(name)
                    origin = Path(module.__file__).resolve()
                    if not origin.is_relative_to(ROOT / 'sources' / directory):
                        raise ValueError(f'Wrong source imported for {name}: {origin}')
                    report['checks'][name] = str(origin)
                from vllm_ascend.utils import enable_custom_op
                if not enable_custom_op():
                    raise ValueError('vLLM-Ascend compiled extension could not be enabled')
                module = importlib.import_module(
                    'cann_ops_transformer.ops.attention.generic_block_sparse_attention')
                for name in ('generic_block_sparse_attention', 'generic_block_sparse_attention_metadata'):
                    if not callable(getattr(module, name, None)):
                        raise ValueError(f'Missing CANN GBSA API: {name}')
                report['checks']['gbsa_api'] = 'imported, device execution still required'
            if args.model:
                report['checks']['checkpoint'] = check_checkpoint(args.model)
            report['status'] = 'PASS'
        except Exception:
            report['error'] = traceback.format_exc()
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({'status': report['status'], 'report': str(args.output)}))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
