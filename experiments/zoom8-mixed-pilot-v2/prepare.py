"""Freeze both training horizons for the compact public-state representation before evaluating returns."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPERIMENTS=HERE.parent
NATIVE_SHA='14da46d302a1845b856dac188cd46921420c111a02f2ef10e87f1a306ce53cfb'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def prepare(design):
    actual=EXPERIMENTS/'generated/zoom8-mixed-v2-build/release/zoom8_mccfr.exe'
    if sha(actual)!=NATIVE_SHA:
        raise ValueError('unverified mixed trainer')
    core=json.loads((EXPERIMENTS/'generated/zoom8-mixed-core-v2/receipt.json').read_bytes())
    if core['native_sha256']!=NATIVE_SHA or core['profile']!='zoom8-mixed-depth-v2':
        raise ValueError('missing verification of native profile')
    base=json.loads((EXPERIMENTS/'zoom8-mixed-pilot-v1/trial.json').read_bytes())
    for label,early,late,purpose in [
        ('matched',16384,65536,'Isolate representation at equal budget on development layouts.'),
        ('trial',65536,262144,'Independent early-versus-late full-hand improvement and server investment decision.')]:
        trial=dict(base,profile='zoom8-mixed-depth-v2',early_iteration=early,late_iteration=late,
                   planned_iterations=late,holdout_design_sha256=sha(design),trainer_sha256=NATIVE_SHA,purpose=purpose)
        out=HERE/(label+'.json')
        if out.exists():
            if json.loads(out.read_bytes())!=trial:
                raise ValueError('attempt to change an existing trial')
        else:
            with out.open('x',encoding='utf8',newline='\n') as file:
                json.dump(trial,file,indent=2)
                file.write('\n')
        print(label,sha(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('design',type=Path)
    prepare(p.parse_args().design)
