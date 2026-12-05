"""Create a disposable controlled checkpoint, then export and query it without training."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--buckets', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path, help='New test-artifact directory')
    cli.add_argument('--release', action='store_true', help='Use Cargo release instead of test/debug profile')
    opt = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = opt.out.resolve()
    buckets = opt.buckets.resolve(strict=True)
    assert all((buckets/name).is_file() for name in ('meta.txt','flop.u16','turn.u16','river.u16'))
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ZOOM8_V7_ZERO_STEP_DIR=str(out), ZOOM8_REAL_BUCKETS=str(buckets), RAYON_NUM_THREADS='1')
    profile = ['--release'] if opt.release else []

    def cargo(command, binary, args, *, test=False):
        cmd = ['cargo', command, '--locked', *profile, '--bin', binary]
        cmd += [*args,'--','--exact','--ignored','--nocapture','--test-threads=1'] if test else ['--',*map(str,args)]
        subprocess.run(cmd, cwd=root, env=env, check=True)

    cargo('run', 'zoom8_mccfr', ['init-mixed-v7', out/'config.json', buckets, '11', '11520', '1', '1'])
    cargo('test','zoom8_mccfr',['v7_zero_step_training::inject_two_controlled_training_rows'],test=True)
    write = json.loads((out/'zero-step-training.json').read_bytes())
    assert write['executed_iterations'] == 0 and len(set(write['v7_keys'])) == 2 and len(set(write['v6_keys'])) == 1
    cargo('run', 'zoom8_mccfr', ['export-average',out,out/'test-only-policy.bin'])
    cargo('test','evaluate',['v7_zero_step_inference::reopen_native_export_and_choose_opposite_actions'],test=True)
    read = json.loads((out/'zero-step-inference.json').read_bytes())
    assert read['training_iterations'] == 0 and [r['action'] for r in read['observed']] == ['Fold','CheckCall']
    print(json.dumps(read, ensure_ascii=False))


if __name__ == '__main__':
    main()
