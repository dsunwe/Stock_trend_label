#!/usr/bin/env python3
"""Verify packaged bytes without importing or deserializing model objects."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'package_manifest.json')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    failures = []
    for name, rec in manifest['files'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            failures.append({'path':name,'reason':'missing or invalid path'})
        elif path.stat().st_size != rec['bytes']:
            failures.append({'path':name,'reason':'size mismatch'})
        elif hashlib.sha256(path.read_bytes()).hexdigest() != rec['sha256']:
            failures.append({'path':name,'reason':'SHA256 mismatch'})
    print(json.dumps({'passed':not failures,'files_checked':len(manifest['files']),
                      'failures':failures},indent=2))
    raise SystemExit(bool(failures))

if __name__ == '__main__':
    main()
