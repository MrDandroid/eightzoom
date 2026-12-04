"""Package a mixed V3 continuation console or a fresh formal V6 Windows training console."""
import argparse
from hashlib import file_digest
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from .mixed_run import validated_config
else:
    from mixed_run import validated_config

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = Path('experiments/zoom8-mixed-local-migration-v1')
GENERATED = Path('experiments/generated/zoom8-mixed-local-migration-v1')
SELECTION = Path('experiments/zoom8-mixed-checkpoint-choice-v1/baseline.json')
MANIFEST = 'windows-bundle.json'
FORMAL_PROFILE = 'zoom8-mixed-depth-v6'
APP_MODULES = (
    '__init__', 'capacity', 'cpu_workers', 'fixed_campaign', 'fixed_campaign_ui', 'jobs',
    'live_training', 'mixed_campaign', 'mixed_continuation', 'mixed_run', 'readiness_calibration',
    'resource_estimator', 'resource_estimator_ui', 'training_progress',
)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def json_file(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Frozen release input SHA256 mismatch: {path}')
    return path


def frozen_assets():
    records = json_file(ROOT / RESEARCH / 'training.json')
    chosen = json_file(ROOT / SELECTION)
    identity = records['identities']
    if chosen['version'] != identity['profile'] or chosen['selected'] != 'V3':
        raise ValueError('Selection and training profile differ')
    yield SELECTION, ROOT / SELECTION
    yield RESEARCH / 'training.json', ROOT / RESEARCH / 'training.json'
    yield Path('bin/zoom8_mccfr.exe'), checked(
        ROOT / GENERATED / 'build/release/zoom8_mccfr.exe', identity['trainer_sha256'])
    iteration = chosen['iterations_per_seed']
    for seed in identity['seeds']:
        source = GENERATED / 'train' / f'seed-{seed}'
        job = ROOT / source
        if seed == identity['seeds'][0]:
            buckets = Path(json_file(job / 'setup.json')['buckets'])
            for name, hash_value in identity['buckets_sha256'].items():
                yield Path('buckets') / name, checked(buckets / name, hash_value)
        selected = chosen['policies'][str(seed)]
        audit = records['seeds'][str(seed)][str(iteration)]
        policy = Path(selected['file'])
        if policy.parent != source or selected['sha256'] != audit['policy_sha256']:
            raise ValueError(f'Invalid selected policy binding for seed {seed}')
        cp = Path('checkpoints') / f'checkpoint-{iteration}'
        marker_path = checked(job / cp / 'complete.json', audit['marker_sha256'])
        marker = json_file(marker_path)
        if (marker['seed'], marker['iteration'], marker['rules']) != (seed, iteration, chosen['version']):
            raise ValueError(f'Checkpoint does not belong to seed {seed}')
        yield source / cp / 'complete.json', marker_path
        for name, hash_key in (('blueprint.bin','checkpoint_sha256'), ('snapshots.sum','snapshot_sha256')):
            yield source / cp / name, checked(job / cp / name, marker[hash_key])
        for config_name in ('setup.json', 'checkpoints/config.json'):
            yield source / config_name, checked(job / config_name, marker['config_sha256'])
        yield policy, checked(ROOT / policy, selected['sha256'])
        meta = Path(str(policy) + '.export.json')
        export = json_file(ROOT / meta)
        for field in ('policy_sha256', 'config_sha256', 'checkpoint_sha256'):
            expected = selected['sha256'] if field == 'policy_sha256' else marker[field]
            if expected != export[field]:
                raise ValueError(f'Export provenance mismatch for seed {seed}: {field}')
        yield meta, ROOT / meta


def files_below(root, exclude):
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in exclude)
        for name in sorted(files):
            yield Path(base, name)


def runtime_files():
    import psutil
    base = Path(sys.base_prefix)
    if sys.platform != 'win32' or sys.maxsize < 2**32 or not (base / 'pythonw.exe').is_file():
        raise ValueError('Build on Windows x64 using a standard Python with Tk and psutil')
    runtime = Path('runtime')
    # Windows resolves the standalone trainer's CRT next to the executable.
    yield Path('bin/vcruntime140.dll'), base / 'vcruntime140.dll'
    for source in sorted(base.iterdir()):
        if source.is_file() and (source.suffix in ('.dll', '.exe') or source.name == 'LICENSE.txt'):
            yield runtime / source.name, source
    for directory in ('DLLs','Lib','tcl'):
        for source in files_below(base / directory, {'__pycache__','site-packages','test','tests','idlelib'}):
            yield runtime / source.relative_to(base), source
    module = Path(psutil.__file__).parent
    for source in files_below(module, {'__pycache__','tests'}):
        yield runtime / 'Lib/site-packages/psutil' / source.relative_to(module), source
    package = distribution('psutil')
    lic = next(item for item in package.files if item.name == 'LICENSE')
    yield Path('licenses/psutil-LICENSE'), Path(package.locate_file(lic))


def application_files(formal=False):
    launchers = ['Start-Training.cmd','Start-Eightzoom.cmd']
    modules = APP_MODULES
    if formal:
        launchers.append('Start-Formal-Training.cmd')
        modules = tuple(m for m in APP_MODULES if m not in ('mixed_campaign','mixed_continuation')) + ('formal_campaign',)
    for file in launchers:
        yield Path(file), ROOT / ('Start-Formal-Training.cmd' if formal else file)
    for name in modules:
        relative = Path('verification/zoom8_selfplay') / (name + '.py')
        yield relative, ROOT / relative
    for name in ('LICENSE','UPSTREAM-LICENSE','UPSTREAM-NOTICE'):
        source = ROOT / name if name == 'LICENSE' else ROOT / 'learning/zoom8_mccfr' / name
        yield Path('licenses') / name, source


def formal_assets(trainer, buckets, evaluator=None):
    hashes = json_file(ROOT / RESEARCH / 'training.json')['identities']['buckets_sha256']
    with tempfile.TemporaryDirectory(dir=trainer.parent) as tmp:
        setup = Path(tmp) / 'setup.json'
        subprocess.run([trainer,'init-mixed-v6',setup,buckets,'11','23041','1','0.1'],check=True)
        configuration = validated_config(setup, FORMAL_PROFILE)
        if configuration['bucket_hashes'] != hashes:
            raise ValueError('The formal V6 trainer or bucket tables have the wrong identity')
        if configuration['mixed_depth'].get('preflop_fill') != 'sampled-empty-only-v1':
            raise ValueError('The formal V6 trainer must support sampled empty preflop rows')
    yield Path('bin/zoom8_mccfr.exe'), trainer
    if evaluator is not None:
        yield Path('bin/evaluate.exe'), evaluator
    for name, value in hashes.items():
        yield Path('buckets') / name, checked(buckets / name, value)


def pack(output, *, formal_trainer=None, formal_evaluator=None, buckets=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    formal = formal_trainer is not None
    if formal_evaluator is not None and not formal:
        raise ValueError('--formal-evaluator requires --formal-trainer')
    assets = formal_assets(formal_trainer.resolve(), buckets.resolve(), formal_evaluator) if formal else frozen_assets()
    entries = {name.as_posix(): source for name, source in
               (*assets, *application_files(formal), *runtime_files())}
    with tempfile.NamedTemporaryFile(suffix='.tmp', dir=output.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        hashes = {}
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, source in sorted(entries.items()):
                hashes[name] = digest(source)
                archive.write(source, name)
            profile = FORMAL_PROFILE if formal else 'zoom8-mixed-depth-v3'
            archive.writestr(MANIFEST, json.dumps(dict(profile=profile,
                runtime=sys.version.split()[0], sha256=hashes), indent=2) + '\n')
        pending.rename(output)
    finally:
        pending.unlink(missing_ok=True)


def install_fresh(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        if set(archive.namelist()) != set(manifest['sha256']) | {MANIFEST}:
            raise ValueError('Archive inventory and manifest differ')
        for name in archive.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Archive entry outside installation: {name}')
        archive.extractall(destination)
    for name, hash_value in manifest['sha256'].items():
        checked(destination / name, hash_value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--extract-new', type=Path, help='Extract and verify in a new directory')
    parser.add_argument('--formal-trainer', type=Path, help='Package formal V6 with a native Windows release executable')
    parser.add_argument('--formal-evaluator', type=Path, help='Include the V6-compatible Windows strategy evaluator')
    parser.add_argument('--buckets',type=Path,default=ROOT.parent.parent/'data/eightzoom-real-v1-20261124/buckets-200')
    args = parser.parse_args()
    pack(args.archive, formal_trainer=args.formal_trainer, formal_evaluator=args.formal_evaluator, buckets=args.buckets)
    if args.extract_new:
        install_fresh(args.archive, args.extract_new)
    print(json.dumps(dict(zip=str(args.archive), bytes=args.archive.stat().st_size,
                          sha256=digest(args.archive))))
