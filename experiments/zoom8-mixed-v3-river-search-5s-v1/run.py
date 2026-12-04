"""Build the read-only V3 A/B judge and run a fixed set of full-hand deals."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
GENERATED = HERE.parent / 'generated'
OUTPUT = GENERATED / HERE.name
DEPS = GENERATED / 'zoom8-mixed-local-migration-v1-judge-build' / 'target' / 'release'
MODELS = GENERATED / 'mixed-v3-desktop-16m-review-v1' / 'selfmatch'
FIELDS = ('rank_price_tree', 'categorical_spend_budget', 'synthetic_stochastic_lag')
SEEDS = (11, 22, 33)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def build(test=False):
    exe = OUTPUT / ('river-judge-tests.exe' if test else 'river-judge.exe')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cmd = ['rustc', '--edition=2021', '-C', 'opt-level=3', '-C', 'link-arg=/Brepro', HERE / 'judge.rs',
           '-o', exe, '-L', f'dependency={DEPS / "deps"}']
    if test:
        cmd.append('--test')
    for libname in ('zoom8_mccfr', 'serde', 'serde_json', 'ring', 'rayon'):
        lib, = (DEPS / 'deps').glob(f'lib{libname}-*.rlib')
        cmd.extend(['--extern', f'{libname}={lib}'])
    for native in (DEPS / 'build').glob('*/out'):
        cmd.extend(['-L', f'native={native}'])
    subprocess.run(cmd, check=True)
    if test:
        subprocess.run([exe,'--nocapture'],check=True)
    print(exe, digest(exe), file=sys.stderr)
    return exe


def check_control(stage):
    compared = 0
    control_dir = OUTPUT / 'legacy-control'
    for seed in SEEDS:
        prev = {}
        with (control_dir / f'seed-{seed}.jsonl').open('rb') as src:
            for line in src:
                item = json.loads(line)
                if item['type'] == 'cluster':
                    for hero in range(8):
                        key = (item['cluster'], FIELDS[item['field']], hero)
                        prev[key] = (item['net'][hero], item['rake'][hero])
        with (stage / f'seed-{seed}' / 'hands.jsonl').open('rb') as src:
            for line in src:
                item = json.loads(line)
                if item['cluster'] >= 16:
                    break
                key = (item['cluster'], item['source'], item['hero'])
                if prev.pop(key) != (item['a_ticks'], item['a_rake_ticks']):
                    raise ValueError(f'direct A differs from frozen native judge: {seed}/{key}')
                compared += 1
        if prev:
            raise ValueError(f'missing {len(prev)} control hands')
    return compared


def run(a):
    stage = OUTPUT / a.stage
    schedule = OUTPUT / f'{a.phase}.json'
    exe = OUTPUT / 'river-judge.exe'
    if a.phase == 'confirm':
        if a.freeze is None:
            raise ValueError('formal run requires the pre-registered freeze file')
        # Registration is written before the formal dataset is run.
        freeze = read(a.freeze)
        if (freeze['clusters'] != a.count or freeze['schedule_sha256'] != digest(schedule)
                or freeze['executable_sha256'] != digest(exe)):
            raise ValueError('formal size, layout, or executable differs from freeze')
    stage.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    def one(seed):
        folder = stage / f'seed-{seed}'
        folder.mkdir()
        with (folder / 'stderr.log').open('xb') as log:
            subprocess.run([exe, MODELS / f'late-{seed}.json', schedule, str(a.count),
                            str(seed), str(a.workers), folder], check=True, stderr=log)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, SEEDS))
    result = dict(clusters=a.count, wall_seconds=time.perf_counter()-start,
                  workers_per_model=a.workers, seeds=SEEDS, executable_sha256=digest(exe),
                  judge_sha256=digest(HERE/'judge.rs'), search_sha256=digest(HERE/'river_search.rs'),
                  schedule_sha256=digest(schedule), model_specs={str(s):digest(MODELS/f'late-{s}.json') for s in SEEDS})
    if a.phase == 'dev' and a.count >= 16:
        result['legacy_control_hands_exact'] = check_control(stage)
    (stage/'run.json').write_text(json.dumps(result, indent=2),encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    sub.add_parser('build')
    sub.add_parser('test')
    r = sub.add_parser('run')
    r.add_argument('--phase', choices=('dev','confirm'), required=True)
    r.add_argument('--stage', required=True)
    r.add_argument('--count', type=int, required=True)
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--freeze', type=Path)
    a = p.parse_args()
    if a.mode in ('build','test'):
        build(a.mode == 'test')
    else:
        run(a)
