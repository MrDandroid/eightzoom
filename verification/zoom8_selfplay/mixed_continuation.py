"""Fork the completed V3 research run without changing its averaging or training schedule."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .mixed_run import PROFILES, latest, validated_config


# The native V3 sparse snapshot accumulator stores sums of 0..255 samples in u16.
# The native profile validator limits the planned schedule to 255 snapshots.
MAX_SNAPSHOTS = 255


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _check_digest(path, expected):
    if not isinstance(expected, str) or not path.is_file() or _digest(path) != expected:
        raise ValueError(f'文件未通过 SHA256 校验：{path}')


def _encode(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')


def _check_payload(checkpoint, marker):
    _check_digest(checkpoint / 'blueprint.bin', marker['checkpoint_sha256'])
    sums = checkpoint / 'snapshots.sum'
    _check_digest(sums, marker['snapshot_sha256'])
    with sums.open('rb') as stream:
        magic, count = stream.read(8), stream.read(8)
    if magic != b'PLSA1\0\0\0' or len(count) != 8 or int.from_bytes(count, 'little') != marker['snapshot_count']:
        raise ValueError(f'翻后平均策略快照的记录数不符：{sums}')


def prepare(source_job: Path, work_job: Path, seed: int, *, expected_marker_sha256: str):
    """Publish a separate working copy on first use, verify an existing copy on resume.

    expected_marker_sha256 must come from the frozen seed's training report. Only
    planned_iterations (the run's upper limit) changes. All historical samples,
    absolute iteration numbers, random streams and update intervals carry forward.
    """
    source, work = Path(source_job).resolve(), Path(work_job).resolve()
    if source.is_relative_to(work) or work.is_relative_to(source):
        raise ValueError('冻结模型与工作任务必须位于互不包含的目录')
    profile = PROFILES['v3']
    config = validated_config(source / 'setup.json', profile)
    initial, stride = config['planned_iterations'], config['snapshot_every']
    if config['seed'] != seed or stride <= 0 or initial % stride or config['schedule']['avg_after'] != stride:
        raise ValueError('冻结存档种子或平均策略累计日程不符')
    planned = MAX_SNAPSHOTS * stride
    if not 0 < initial < planned:
        raise ValueError('原日程没有可以安全继续累计的空间')
    original = source / 'checkpoints' / f'checkpoint-{initial}'
    _check_digest(original / 'complete.json', expected_marker_sha256)
    marker = _read(original / 'complete.json')
    _check_digest(source / 'checkpoints/config.json', marker['config_sha256'])
    if (_read(source / 'checkpoints/config.json') != config
            or (marker['iteration'], marker['seed'], marker['rules']) != (initial, seed, profile)
            or marker['mixed_depth'] != config['mixed_depth'] or marker['bucket_hashes'] != config['bucket_hashes']
            or marker['last_snapshot_iteration'] != initial or marker['snapshot_count'] != initial // stride):
        raise ValueError('冻结存档与配置、累计或迭代记录不一致')

    config_data = _encode(dict(config, planned_iterations=planned))
    config_hash = hashlib.sha256(config_data).hexdigest()
    origin = dict(seed=seed, baseline_iteration=initial, planned=planned,
                  source_marker_sha256=expected_marker_sha256)
    derived_marker = dict(marker, config_sha256=config_hash,
                          derived_from_marker_sha256=expected_marker_sha256)
    if not work.exists():
        work.parent.mkdir(parents=True, exist_ok=True)
        # The work and staging directories are siblings, so publication is one rename.
        with tempfile.TemporaryDirectory(prefix='.v3-prepare-', dir=work.parent) as tmp:
            stage = Path(tmp) / 'job'
            checkpoint = stage / 'checkpoints' / original.name
            checkpoint.mkdir(parents=True)
            for name in ('blueprint.bin', 'snapshots.sum'):
                shutil.copyfile(original / name, checkpoint / name)
            _check_payload(checkpoint, marker)
            (checkpoint / 'complete.json').write_bytes(_encode(derived_marker))
            (stage / 'checkpoints/config.json').write_bytes(config_data)
            (stage / 'setup.json').write_bytes(config_data)
            (stage / 'origin.json').write_bytes(_encode(origin))
            try:
                stage.rename(work)
            except OSError:
                if not (work / 'origin.json').is_file():
                    raise

    if not (work / 'origin.json').is_file() or _read(work / 'origin.json') != origin:
        raise ValueError(f'工作目录已有其他任务：{work}')
    _check_digest(work / 'setup.json', config_hash)
    _check_digest(work / 'checkpoints/config.json', config_hash)
    base = work / 'checkpoints' / original.name
    if _read(base / 'complete.json') != derived_marker:
        raise ValueError('工作目录的起始存档来源不符')
    iteration, newest = latest(work / 'checkpoints', profile)
    if (not initial <= iteration <= planned or newest.get('seed') != seed
            or newest.get('config_sha256') != config_hash or newest.get('mixed_depth') != config['mixed_depth']
            or newest.get('bucket_hashes') != config['bucket_hashes']):
        raise ValueError('工作目录的最新存档与任务配置不符')
    _check_payload(work / 'checkpoints' / f'checkpoint-{iteration}', newest)
    return dict(origin, iteration=iteration)
