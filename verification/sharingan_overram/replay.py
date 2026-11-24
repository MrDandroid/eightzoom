"""Read-only portable evidence replay; no E: file, models, or experiment launch."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import tempfile
from . import analysis
from .publish import DEST, CAP, CHUNK


def safe_relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\0' in value:
        raise ValueError('invalid portable evidence path')
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or '..' in path.parts or path.as_posix() != value or value.endswith('/'):
        raise ValueError('evidence path must be normalized and relative')
    return path


def bounded_digest(path, expected_size):
    value, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        while chunk := stream.read(min(CHUNK, expected_size-count+1)):
            count += len(chunk)
            if count > expected_size:
                raise ValueError('gzip grew beyond declared cap')
            value.update(chunk)
    if count != expected_size:
        raise ValueError('gzip length changed')
    return value.hexdigest()


def unpack(artifact, temporary, max_bytes=CAP):
    artifact, temporary = Path(artifact).resolve(strict=True), Path(temporary).resolve(strict=True)
    if not 0 < max_bytes <= CAP:
        raise ValueError('invalid replay cap')
    manifest_path = artifact / 'artifact-manifest.json'
    if not manifest_path.resolve(strict=True).is_relative_to(artifact):
        raise ValueError('manifest path escapes artifact directory')
    if manifest_path.stat().st_size > 8 << 20:
        raise ValueError('manifest size cap exceeded')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    entries = manifest['entries']
    if manifest.get('format') != 'sharingan-overram-lossless-v1' or len(entries) > 10000:
        raise ValueError('unsupported manifest format/count')
    total, compressed, names, sources = 0, 0, set(), set()
    for entry in entries:
        raw, zipped = safe_relative(entry['raw_path']), safe_relative(entry['gzip_path'])
        if str(zipped) != 'raw/' + str(raw) + '.gz' or str(raw) in names or str(zipped) in sources:
            raise ValueError('duplicate or inconsistent manifest path')
        names.add(str(raw)); sources.add(str(zipped))
        for key in ('source_bytes', 'gzip_bytes'):
            if type(entry[key]) is not int or entry[key] < 0:
                raise ValueError('invalid declared byte count')
        total += entry['source_bytes']; compressed += entry['gzip_bytes']
        if total > max_bytes or compressed > max_bytes:
            raise ValueError('replay evidence exceeds total byte cap')
    if manifest.get('total_raw_bytes') != total:
        raise ValueError('manifest total differs from entries')
    for entry in entries:
        source = (artifact / entry['gzip_path']).resolve(strict=True)
        if not source.is_relative_to(artifact) or source.stat().st_size != entry['gzip_bytes']:
            raise ValueError('gzip path escape/size mismatch')
        if bounded_digest(source,entry['gzip_bytes']) != entry['gzip_sha256']:
            raise ValueError('gzip SHA256 mismatch')
        output = temporary / entry['raw_path']
        if not output.resolve().is_relative_to(temporary):
            raise ValueError('temporary output path escape')
        output.parent.mkdir(parents=True, exist_ok=True)
        hashed, count = hashlib.sha256(), 0
        with gzip.open(source, 'rb') as stream, output.open('xb') as target:
            while chunk := stream.read(min(CHUNK, entry['source_bytes'] - count + 1)):
                count += len(chunk)
                if count > entry['source_bytes']:
                    raise ValueError('decompressed stream exceeds declared byte count')
                hashed.update(chunk); target.write(chunk)
        if count != entry['source_bytes'] or hashed.hexdigest() != entry['source_sha256']:
            raise ValueError('raw SHA256/size mismatch')
    by_name = {entry['raw_path']: entry for entry in entries}
    expected_frozen = Counter()
    for name in ('base/frozen.json', 'attempt2/frozen.json'):
        if name not in by_name:
            raise ValueError('both archived frozen manifests are required')
        frozen_manifest = json.loads((temporary / name).read_text(encoding='utf-8-sig'))
        expected_frozen.update(frozen_manifest['hashes'].values())
    frozen_records = manifest.get('frozen_artifacts', [])
    if Counter(item['expected_sha256'] for item in frozen_records) != expected_frozen:
        raise ValueError('portable frozen records do not cover both frozen manifests')
    snapshots, excluded = 0, 0
    for frozen in frozen_records:
        snapshot = frozen.get('snapshot_raw_path')
        if snapshot is None:
            if frozen.get('binary_excluded') is not True or frozen.get('verified_at_publication') is not True:
                raise ValueError('unverified excluded frozen artifact')
            excluded += 1
        else:
            safe_relative(snapshot)
            if snapshot not in by_name or by_name[snapshot]['source_sha256'] != frozen['expected_sha256']:
                raise ValueError('archived frozen source hash mismatch')
            snapshots += 1
    return dict(manifest=manifest, verified_artifacts=len(entries), verified_raw_bytes=total,
                frozen_source_snapshots_verified=snapshots, binaries_excluded=excluded)


def replay(artifact=DEST, *, analyzer=analysis.analyze):
    with tempfile.TemporaryDirectory(prefix='eightzoom-overram-replay-') as directory:
        checked = unpack(artifact, directory)
        # Native Windows paths are metadata, not filesystem authority. Normalize
        # only these references in the verified temporary copy for Linux/macOS
        # replay; archived bytes and original sources remain unchanged.
        native_path = Path(directory) / 'attempt2/full-trace.summary.json'
        if native_path.exists():
            native = json.loads(native_path.read_text(encoding='utf-8-sig'))
            for stage in native.get('stages', []):
                for key in ('bitmap_path', 'ordered_pages_u32le_path'):
                    if isinstance(stage.get(key), str):
                        stage[key] = stage[key].replace('\\', '/').rsplit('/', 1)[-1]
            native_path.write_text(json.dumps(native), encoding='utf-8')
        result = analyzer(Path(directory) / 'attempt2')
    return dict(verified_artifacts=checked['verified_artifacts'],
                verified_raw_bytes=checked['verified_raw_bytes'],
                frozen_source_snapshots_verified=checked['frozen_source_snapshots_verified'],
                binaries_excluded=checked['binaries_excluded'], analysis=result,
                temporary_native_path_references_relocated=True,
                original_source_paths_accessed=False, weights_or_fixture_accessed=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, default=DEST)
    args = parser.parse_args()
    result = replay(args.artifact)
    print(json.dumps(dict(verified_artifacts=result['verified_artifacts'],
        verified_raw_bytes=result['verified_raw_bytes'],
        engineering_workload_verdict=result['analysis']['engineering_workload_verdict'],
        download_gate_verdict=result['analysis']['download_gate_verdict'])))
