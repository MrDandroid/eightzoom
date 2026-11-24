"""Publish completed evidence losslessly; never rerun an experiment or read weights."""
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
from .control import ROOT, WORK

DEST = WORK / 'experiments/sharingan-overram-v1'
CAP = 1 << 30
CHUNK = 65536


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(CHUNK):
            value.update(chunk)
    return value.hexdigest()


def pack_file(source, destination, raw_path):
    """Stream one artifact; source identity, size and mtime must remain stable."""
    before = source.stat()
    hashed, count = hashlib.sha256(), 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as stream, destination.open('xb') as output:
        with gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0) as zipped:
            while chunk := stream.read(CHUNK):
                count += len(chunk)
                if count > before.st_size:
                    raise ValueError('source grew while packaging')
                hashed.update(chunk)
                zipped.write(chunk)
    after = source.stat()
    if count != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f'source changed while packaging: {source}')
    return dict(raw_path=raw_path, gzip_path='raw/' + raw_path + '.gz',
                source_bytes=count, source_sha256=hashed.hexdigest(),
                source_mtime_ns=before.st_mtime_ns, source_mtime_ns_after=after.st_mtime_ns,
                gzip_bytes=destination.stat().st_size, gzip_sha256=digest(destination))


def selected_files(root):
    allowed = {'.json', '.jsonl', '.log', '.bitmap', '.u32le', '.csv', '.txt'}
    sentinels = {'ETW_READY', 'ETW_STOP', 'STOP', 'FAILED'}
    for directory, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in ('target', '__pycache__', '.git')
                                 and not Path(directory, d).is_symlink() and not Path(directory, d).is_junction())
        for name in sorted(files):
            path = Path(directory, name)
            if path.is_symlink() or path.is_junction():
                raise ValueError(f'evidence contains a link: {path}')
            if path.suffix.lower() in allowed or name in sentinels:
                relative = path.relative_to(root)
                if relative.parts[0] == 'attempt2':
                    raw = relative.as_posix()
                else:
                    raw = 'base/' + relative.as_posix()
                yield raw, path


def publish(root=ROOT, destination=DEST, work=WORK):
    root, destination, work = Path(root), Path(destination), Path(work)
    if destination.exists():
        raise RuntimeError('published evidence already exists; never overwrite')
    for attempt in (root, root / 'attempt2'):
        if not (attempt / 'execution.json').is_file():
            raise RuntimeError('both attempts must have finished execution records')
    cleanup = read(root / 'attempt2/postrun-cleanup.json')
    if cleanup.get('cleaned') is not True or cleanup.get('explicit_cleanup_result', {}).get('removed') is not True:
        raise RuntimeError('explicit Attempt 2 postrun cleanup must be complete')
    selected = dict(selected_files(root))
    frozen_checks = []
    for attempt in (root, root / 'attempt2'):
        frozen = read(attempt / 'frozen.json')
        for name, expected in frozen['hashes'].items():
            source = Path(name)
            if not source.is_absolute():
                source = work / source
            actual = digest(source)
            if actual != expected:
                raise ValueError(f'frozen hash mismatch: {source}')
            # Binary is checked locally but deliberately excluded from delivery.
            snapshot = None
            if source.suffix.lower() not in ('.exe', '.dll', '.pdb', '.plcp'):
                snapshot = f'sources/{expected}/{source.name}'
                selected[snapshot] = source
            frozen_checks.append(dict(attempt=attempt.name, source_reference=str(source),
                expected_sha256=expected, verified_at_publication=True,
                snapshot_raw_path=snapshot, binary_excluded=snapshot is None))
    # Include the review/replay code as inert source snapshots, never execute it
    # from the archive. Frozen input snapshots above remain independently named.
    code = work / 'verification/sharingan_overram'
    if code.is_dir():
        for source in sorted(code.glob('*.py')):
            selected['sources/final-review/' + source.name] = source
    total = sum(path.stat().st_size for path in selected.values())
    if total > CAP:
        raise ValueError('publication exceeds 1 GiB raw evidence cap')
    destination.mkdir(parents=True, exist_ok=False)
    entries = []
    for raw_path, source in sorted(selected.items()):
        output = destination / 'raw' / (raw_path + '.gz')
        entries.append(pack_file(source, output, raw_path))
    by_name = {entry['raw_path']: entry for entry in entries}
    for item in frozen_checks:
        snapshot = item['snapshot_raw_path']
        if snapshot and by_name[snapshot]['source_sha256'] != item['expected_sha256']:
            raise ValueError('frozen source changed during publication')
        if digest(Path(item['source_reference'])) != item['expected_sha256']:
            raise ValueError('frozen artifact changed during publication')
    manifest = dict(format='sharingan-overram-lossless-v1',
        published_utc=datetime.now(timezone.utc).isoformat(), total_raw_bytes=total,
        entries=entries, frozen_artifacts=frozen_checks,
        replay_analysis_root='attempt2', replay_is_read_only=True,
        binaries_and_weights_included=False, source_evidence_unchanged=True,
        scope='Both attempts; SHA256 raw and gzip streams; binaries checked locally but excluded. Replay validates archived evidence without E: access or experiment execution.')
    with (destination / 'artifact-manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    return dict(destination=str(destination), artifacts=len(entries), total_raw_bytes=total)


if __name__ == '__main__':
    print(json.dumps(publish()))
