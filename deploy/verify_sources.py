"""Verify the source-only snapshot without importing NPU libraries."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'provenance/source-files.json').read_text())
bad = [name for name, digest in manifest['files'].items()
       if not (root / name).is_file()
       or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
if bad:
    raise SystemExit('Changed/missing source files: ' + ', '.join(bad[:20]))
print(f"PASS: {len(manifest['files'])} frozen source files")
