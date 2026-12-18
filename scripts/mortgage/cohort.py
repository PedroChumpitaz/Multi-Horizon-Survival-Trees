"""Validate a fresh export independently of gzip timestamps."""
import gzip
import hashlib
import json
from pathlib import Path

def check(freeze, canonical):
    ref = Path(__file__).resolve().parents[2] / 'configs'
    def protocol(path):
        def strip_hashes(obj):
            return {k:v for k,v in obj.items() if not k.endswith('sha256')}
        return json.loads(path.read_text(), object_hook=strip_hashes)
    if protocol(freeze) != protocol(ref/'reference'/freeze.name):
        raise ValueError('Mortgage protocol mismatch')
    entries = (ref/'cohort.sha256').read_text().splitlines()
    if len(entries) != 16:
        raise ValueError('Expected cohort and 15 split files')
    for line in entries:
        digest, name = line.split()
        with gzip.open(canonical.parent/name) as stream:
            if hashlib.sha256(stream.read()).hexdigest() != digest:
                raise ValueError(name)
