"""Download the pinned public AISBench/GPQA archives and verify their hashes."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
for manifest_name, archive_name, target in (
    ('aisbench-manifest.json', 'aisbench.zip', root),
    ('dataset-manifest.json', 'gpqa.zip', root / 'datasets'),
):
    manifest = json.loads((root / manifest_name).read_text())
    archive = root / archive_name
    if not archive.exists():
        with urllib.request.urlopen(manifest.get('archive_url') or manifest['source_url'], timeout=120) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == manifest['archive_sha256'], archive_name
        archive.write_bytes(data)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['archive_sha256'], archive_name
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = Path(item.filename)
            assert not parts.is_absolute() and '..' not in parts.parts
            dest = target / parts
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                data = z.read(item)
                if dest.exists():
                    assert dest.read_bytes() == data, dest
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
    print(f'{archive_name}: verified and extracted')
# Verify the exact CSV and critical implementation files before installation.
from run_gpqa import verify_inputs
verify_inputs()
print('Pinned AISBench sources and all 198 GPQA Diamond rows verified.')
