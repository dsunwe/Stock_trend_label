"""Package experiment evidence and private inputs; source code stays in Git."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--statistics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    sources = {}
    for prefix, root in [('experiment', args.run), ('statistics', args.statistics),
                         ('model_inputs', HERE/'newdata'/'model_inputs')]:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix not in {'.tmp', '.log', '.py', '.pyc'}:
                name = prefix+'/'+str(path.relative_to(root))
                if name in sources:
                    raise ValueError('Archive path collision: '+name)
                sources[name] = path
    sources[args.report.name] = args.report
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'code_commit_local': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip(),
        'code_location': 'research/cross_industry in the project Git repository. Code is not duplicated in this data archive. The recorded local commit has not been pushed by this task.',
        'protocol_sha256': sha(HERE/'protocol.json'),
        'freeze_manifest_sha256': sha(HERE/'freeze_manifest.json'),
        'source_code_sha256': {p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
        'scope': 'Private experimental evidence and inputs. Public data redistribution rights are not established by this package.',
        'files': {name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for name, p in sources.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sources.items():
            archive.write(path, name)
        archive.writestr('archive_manifest.json', json.dumps(manifest, indent=2)+'\n')
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise AssertionError('Archive CRC failed')
        for name, rec in manifest['files'].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != rec['sha256']:
                raise AssertionError('Archive byte mismatch: '+name)
    print(json.dumps({'archive':str(args.output), 'files':len(sources), 'bytes':args.output.stat().st_size}))


if __name__ == '__main__':
    main()
