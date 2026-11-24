"""Audit complete raw checkpoints on one frozen native abstract-query histogram."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .campaign import SEEDS, sha
from .maturation import CLUSTERS, DECK_SEED
from .score import FIELDS, mix_keys, read_snapshots, read_state


STAGES = (200000, 750000)
CONTROLS = ('uniform', 'fold_free_check')
SOURCES = ('MATCHED_EXPORT_WEIGHT', 'KEY_MISSING', 'EMPTY_EXPORT_WEIGHT',
           'NONPOSITIVE_NONZERO_EXPORT_WEIGHT')
LOOKUP_COUNTS = ('hero_decisions_by_street', 'matched_by_street', 'missing_by_street',
                 'empty_export_weights_by_street')
COUNTS = ('KEY_MISSING', 'AVERAGE_EMPTY', 'AVERAGE_POSITIVE', 'AVERAGE_NEAR_UNIFORM',
          'AVERAGE_NONUNIFORM', 'CURRENT_ALL_ZERO', 'CURRENT_NONZERO', 'CURRENT_HAS_POSITIVE')
STREETS = ('preflop', 'flop', 'turn', 'river')
SHA256 = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unsigned(value, stop):
    return type(value) is int and 0 <= value < stop


def native_rows(path, digest):
    with path.open('rb') as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                yield json.loads(raw)
            except (ValueError, UnicodeError) as error:
                raise ValueError(f'invalid native JSON at line {line_no}') from error


def model_coordinates(arm):
    path = Path(arm)
    seed = re.fullmatch(r'seed-(\d+)', path.parent.name)
    stage = re.fullmatch(r'average-dense-(\d+)\.bin', path.name)
    require(seed and stage, f'invalid dense model label {arm}')
    return int(seed[1]), int(stage[1])


def read_protocol(protocol, expected_clusters):
    require(protocol.get('type') == 'protocol' and protocol.get('version') == 'zoom8-independent-synthetic-v1',
            'one leading native evaluation protocol required')
    n = protocol.get('clusters_per_field')
    require(type(n) is int and n == expected_clusters and n > 1, 'unexpected protocol cluster count')
    require(protocol.get('fields') == len(FIELDS) and protocol.get('hero_rotations') == 8
            and protocol.get('original_bb_ticks') == 200 and protocol.get('deck_seed') == DECK_SEED
            and protocol.get('unknown_policy') == 'uniform' and protocol.get('shape_mismatch_is_fatal') is True,
            'unexpected native evaluation protocol')
    models = protocol.get('models')
    require(isinstance(models, list) and len(models) == len(SEEDS) * len(STAGES)
            and all(isinstance(arm, str) for arm in models), 'expected six dense model paths')
    require({model_coordinates(arm) for arm in models} == {(s, n) for s in SEEDS for n in STAGES},
            'expected each dense seed and stage once')
    hashes = protocol.get('model_sha256')
    require(isinstance(hashes, dict) and set(hashes) == set(models)
            and all(isinstance(h, str) and SHA256.fullmatch(h) for h in hashes.values()),
            'incomplete or invalid protocol model SHA256 mapping')
    return models, hashes


def check_native_diagnostics(row, hands):
    require(row.get('complete_hands') == hands and row.get('illegal_count') == 0
            and row.get('conservation_failures') == 0 and row.get('shape_mismatch_by_street') == [0] * 4,
            f"incomplete/illegal/conservation/shape diagnostics for {row.get('arm')}")


def diagnostic_counts(row, label):
    counts = [row.get(key) for key in LOOKUP_COUNTS]
    require(all(isinstance(values, list) and len(values) == len(STREETS)
                and all(unsigned(n, 2**64) for n in values) for values in counts),
            f'invalid decision counts for {label}')
    return counts


def read_arm(rows, arm, model_hash, cluster_count, histogram):
    seen_clusters = [bytearray(cluster_count) for _ in FIELDS]
    decisions = [[[0] * len(STREETS) for _ in LOOKUP_COUNTS] for _ in FIELDS]
    source_counts = [[Counter() for _ in STREETS] for _ in FIELDS]
    seen_queries = set()
    for row in rows:
        require(row.get('arm') == arm, f'missing or unexpected native arm record for {arm}')
        kind = row.get('type')
        if kind == 'cluster':
            require(row.get('field') in FIELDS, 'invalid cluster field')
            field = FIELDS.index(row['field'])
            cluster = row.get('cluster')
            require(unsigned(cluster, cluster_count) and not seen_clusters[field][cluster],
                    f'duplicate or invalid cluster for {arm}')
            seen_clusters[field][cluster] = 1
            check_native_diagnostics(row, 8)
            for totals, counts in zip(decisions[field], diagnostic_counts(row, arm)):
                for street, count in enumerate(counts):
                    totals[street] += count
        elif kind == 'source_query':
            field, street, history, bucket, n, weight, source = (
                row.get(name) for name in ('field', 'street', 'history', 'bucket', 'n_actions', 'count', 'query_source')
            )
            require(model_hash is not None and unsigned(field, len(FIELDS)) and unsigned(street, len(STREETS))
                    and unsigned(history, 2**64) and unsigned(bucket, 2**32)
                    and unsigned(n, 25) and n > 0 and unsigned(weight, 2**64) and weight > 0 and source in SOURCES,
                    f'invalid source_query for {arm}')
            probe = field, street, history, bucket, n
            native_key = (*probe, source)
            require(native_key not in seen_queries, f'duplicate source_query for {arm}')
            seen_queries.add(native_key)
            source_counts[field][street][source] += weight
            if histogram is not None:
                histogram[probe] += weight
        elif kind == 'summary':
            break
        else:
            raise ValueError(f'unexpected native row {kind} for {arm}')
    else:
        raise ValueError(f'missing summary for {arm}')

    require(all(all(seen) for seen in seen_clusters), f'incomplete clusters for {arm}')
    check_native_diagnostics(row, 8 * len(FIELDS) * cluster_count)
    require(row.get('accepted') is True and row.get('shape_mismatch_is_fatal') is True
            and row.get('unknown_policy') == 'uniform'
            and row.get('unknown_policy_applies') is (model_hash is not None), f'invalid native summary for {arm}')
    for summary, *by_field in zip(diagnostic_counts(row, arm), *decisions):
        require(summary == [sum(values) for values in zip(*by_field)], f'summary decision totals differ for {arm}')
    if model_hash is not None:
        for field, lookup in enumerate(decisions):
            for street, (total, matched, missing, empty) in enumerate(zip(*lookup)):
                by_source = source_counts[field][street]
                require((total, matched, missing, empty) == (
                    by_source.total(), by_source.total() - by_source['KEY_MISSING'], by_source['KEY_MISSING'],
                    by_source['EMPTY_EXPORT_WEIGHT'] + by_source['NONPOSITIVE_NONZERO_EXPORT_WEIGHT']),
                    f'source_query decision totals differ for {arm}, field {field}, street {street}')
        integrity = next(rows, {})
        require(integrity.get('type') == 'model_integrity' and integrity.get('arm') == arm
                and integrity.get('sha256') == model_hash and integrity.get('unchanged_after_evaluation') is True,
                f'native model integrity/hash mismatch for {arm}')


def read_native(path, anchor, expected_clusters):
    digest = hashlib.sha256()
    histogram = Counter()
    with closing(native_rows(path, digest)) as rows:
        protocol = next(rows, {})
        models, hashes = read_protocol(protocol, expected_clusters)
        anchor_label = next(arm for arm in models if model_coordinates(arm) == (11, 750000))
        anchor_path = Path(anchor_label)
        require(anchor_path.is_file() and anchor.is_file() and anchor_path.samefile(anchor),
                'anchor must be the protocol seed-11/average-dense-750000.bin')
        for arm in (*models, *CONTROLS):
            read_arm(rows, arm, hashes.get(arm), expected_clusters, histogram if arm == anchor_label else None)
        end = object()
        require(next(rows, end) is end, 'unexpected trailing native record')
    probes = sorted(histogram.items())
    require({p[:2] for p, _ in probes} == {(f, s) for f in range(len(FIELDS)) for s in range(len(STREETS))},
            'anchor requires source_query decisions in every field and street')
    return models, hashes, anchor_label, digest.hexdigest(), probes


def verified_checkpoint(arm, policy_hash):
    policy = Path(arm)
    seed, stage = model_coordinates(arm)
    checkpoint = policy.parent / f'checkpoint-{stage}'
    sidecar = json.loads(policy.with_suffix('.bin.export.json').read_bytes())
    require(sidecar.get('format') == 'zoom8-export-provenance-v1'
            and sidecar.get('mode') == 'average_or_uniform', f'invalid sidecar mode/format for {arm}')
    source = sidecar.get('source')
    require(isinstance(source, str) and Path(source).is_dir() and checkpoint.is_dir()
            and os.path.samefile(source, checkpoint), f'sidecar source does not match checkpoint directory for {arm}')
    marker = json.loads((checkpoint / 'complete.json').read_bytes())
    require(sidecar.get('iteration') == marker.get('iteration') == stage
            and marker.get('seed') == seed and marker.get('teacher_used') is False,
            f'sidecar/checkpoint stage, seed or Teacher metadata mismatch for {arm}')
    require(sidecar.get('policy_sha256') == policy_hash, f'sidecar policy hash differs from native protocol for {arm}')
    raw = checkpoint / 'blueprint.bin'
    snapshot = checkpoint / 'snapshots.sum'
    raw_hash = marker.get('checkpoint_sha256')
    snapshot_hash = marker.get('snapshot_sha256')
    require(isinstance(raw_hash, str) and SHA256.fullmatch(raw_hash)
            and sidecar.get('checkpoint_sha256') == raw_hash and sha(raw) == raw_hash,
            f'raw checkpoint hash mismatch for {arm}')
    require(isinstance(snapshot_hash, str) and SHA256.fullmatch(snapshot_hash)
            and sidecar.get('snapshot_sha256') == snapshot_hash and sha(snapshot) == snapshot_hash,
            f'snapshot hash mismatch for {arm}')
    return raw, snapshot, raw_hash, snapshot_hash


def join_records(records, wanted):
    """Search sorted probe keys against every unsorted 250k-record block."""
    # The high-bit filter eliminates most binary searches without excluding any
    # exact match. Its memory stays fixed regardless of the raw index size.
    prefix_bits = 23
    shift = 64 - prefix_bits
    prefixes = np.zeros(1 << prefix_bits, dtype=bool)
    prefixes[wanted >> shift] = True
    found = np.full(len(wanted), -1, dtype='i8')
    for start in range(0, len(records), 250000):
        keys = records[start:start + 250000]['key']
        candidates = np.flatnonzero(prefixes[keys >> shift])
        query_keys = keys[candidates]
        positions = np.searchsorted(wanted, query_keys)
        in_range = positions < len(wanted)
        matching = in_range & (wanted[np.minimum(positions, len(wanted) - 1)] == query_keys)
        hits = positions[matching]
        require(len(np.unique(hits)) == len(hits) and np.all(found[hits] < 0), 'duplicate probed raw index key')
        found[hits] = start + candidates[matching]
    return found


def summarize_probe(probe, index, records, arena, sums):
    if index < 0:
        return ('KEY_MISSING',), None, None
    field, street, history, bucket, n = probe
    record = records[index]
    require(int(record['n']) == n, f'raw n_actions mismatch at {probe}')
    require(bool(record['avg']) == (street == 0), f'raw with_avg/street mismatch at {probe}')
    offset = int(record['offset'])
    regrets = arena[offset:offset + n].tolist()
    counts = ['CURRENT_NONZERO' if any(regrets) else 'CURRENT_ALL_ZERO']
    positive = [max(0, regret) for regret in regrets]
    current_mass = sum(positive)
    current_tv = 0.0
    if current_mass:
        counts.append('CURRENT_HAS_POSITIVE')
        current_tv = sum(abs(x * n - current_mass) for x in positive) / (2 * n * current_mass)

    if street == 0:
        weights = arena[offset + n:offset + 2 * n].tolist()
        require(min(weights) >= 0, f'negative preflop average slot at {probe}')
    elif offset < len(sums):
        require(offset + n <= len(sums), f'snapshot coverage splits queried row at {probe}')
        weights = sums[offset:offset + n].tolist()
    else:
        weights = []
    mass = sum(weights)
    if not mass:
        counts.append('AVERAGE_EMPTY')
        return counts, None, current_tv
    distance = sum(abs(x * n - mass) for x in weights)
    scale = 2 * n * mass
    # Compare the integer ratio to 1/100 before converting to float.
    counts.extend(('AVERAGE_POSITIVE', 'AVERAGE_NONUNIFORM' if 100 * distance >= scale else 'AVERAGE_NEAR_UNIFORM'))
    return counts, distance / scale, current_tv


def group_results(probes, indexes, records, arena, sums, denominators):
    totals = [Counter({count: 0 for count in COUNTS}) for _ in denominators]
    average_tvs = [0.0] * len(totals)
    current_tvs = [0.0] * len(totals)
    for (probe, weight), index in zip(probes, indexes):
        counts, average_tv, current_tv = summarize_probe(probe, index, records, arena, sums)
        field, street = probe[:2]
        for group in (4 * field + street, 4 * len(FIELDS) + street):
            for count in counts:
                totals[group][count] += weight
            if average_tv is not None:
                average_tvs[group] += weight * average_tv
            if current_tv is not None:
                current_tvs[group] += weight * current_tv
    groups = []
    for denominator, counts, average_tv, current_tv in zip(denominators, totals, average_tvs, current_tvs):
        present = denominator['query_visits'] - counts['KEY_MISSING']
        positive = counts['AVERAGE_POSITIVE']
        require(present == sum(counts[k] for k in ('AVERAGE_EMPTY', 'AVERAGE_POSITIVE'))
                and positive == sum(counts[k] for k in ('AVERAGE_NEAR_UNIFORM', 'AVERAGE_NONUNIFORM'))
                and present == sum(counts[k] for k in ('CURRENT_ALL_ZERO', 'CURRENT_NONZERO'))
                and counts['CURRENT_HAS_POSITIVE'] <= counts['CURRENT_NONZERO'], 'inconsistent coverage partition')
        groups.append(dict(denominator, **counts, average_tv_weighted_mean=average_tv / positive if positive else None,
                           current_tv_weighted_mean_present=current_tv / present if present else None))
    return groups


def audit_target(arm, policy_hash, probes, wanted, inverse, denominators):
    raw, snapshot, raw_hash, snapshot_hash = verified_checkpoint(arm, policy_hash)
    records = arena = sums = None
    try:
        records, arena = read_state(raw)
        coverage, sums = read_snapshots(snapshot)
        require(sums is not None and coverage and coverage[-1] == len(sums) <= len(arena),
                f'invalid snapshot coverage length for {arm}')
        indexes = join_records(records, wanted)[inverse]
        groups = group_results(probes, indexes, records, arena, sums, denominators)
    finally:
        for mapping in (sums, arena, records):
            if mapping is not None:
                mapping._mmap.close()
    return dict(policy_sha256=policy_hash, checkpoint=str(raw.parent), checkpoint_sha256=raw_hash,
                snapshot_sha256=snapshot_hash, groups=groups)


def freeze_histogram(probes):
    digest = hashlib.sha256()
    groups = [dict(field=field, street=street, query_visits=0, unique_abstract_queries=0)
              for field in (*FIELDS, 'pooled') for street in range(len(STREETS))]
    for probe, weight in probes:
        digest.update(json.dumps((*probe, weight), separators=(',', ':')).encode('ascii') + b'\n')
        field, street = probe[:2]
        for group in (groups[4 * field + street], groups[4 * len(FIELDS) + street]):
            group['query_visits'] += weight
            group['unique_abstract_queries'] += 1
    return digest.hexdigest(), groups


def write_new(path, payload):
    # Stage on the same volume and publish by exclusive hardlink. Even an external
    # kill during staging cannot leave a truncated result at the requested path.
    with tempfile.TemporaryDirectory(prefix=f'.{path.name}-', dir=path.parent) as staging:
        staged = Path(staging) / 'payload.json'
        with staged.open('wb') as stream:
            stream.write(json.dumps(payload, indent=2, allow_nan=False).encode('utf-8') + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)


def main(native_jsonl, anchor_export, output_json, *, expected_clusters=CLUSTERS):
    require(__debug__, 'raw decoder integrity checks require normal Python assertion handling')
    native, anchor, output = map(Path, (native_jsonl, anchor_export, output_json))
    freeze_path = output.with_suffix(output.suffix + '.freeze.json')
    for path in (output, freeze_path):
        if os.path.lexists(path):
            raise FileExistsError(path)
    models, policy_hashes, anchor_label, source_hash, probes = read_native(native, anchor, expected_clusters)
    actual_anchor_hash = sha(anchor)
    require(actual_anchor_hash == policy_hashes[anchor_label], f'actual policy hash mismatch for {anchor_label}')
    histogram_hash, denominators = freeze_histogram(probes)
    frozen = dict(format='zoom8-common-probes-freeze-v1', source=str(native), source_sha256=source_hash,
                  anchor=anchor_label, anchor_sha256=actual_anchor_hash, model_sha256=policy_hashes,
                  clusters_per_arm=len(FIELDS) * expected_clusters, probe_histogram_sha256=histogram_hash,
                  histogram_encoding='Compact ASCII JSON lines [field_id,street,history,bucket,n_actions,count], sorted by the first five coordinates, with a final LF.',
                  field_ids=FIELDS, streets=STREETS, query_visits=sum(w for _, w in probes),
                  unique_abstract_queries=len(probes), groups=denominators)
    write_new(freeze_path, frozen)
    print(json.dumps(dict(frozen=str(freeze_path), probe_histogram_sha256=histogram_hash)), flush=True)

    keys = mix_keys([p[2] for p, _ in probes], [p[3] for p, _ in probes])
    wanted, inverse = np.unique(keys, return_inverse=True)
    targets = {}
    for arm in models:
        actual_hash = actual_anchor_hash if arm == anchor_label else sha(arm)
        require(actual_hash == policy_hashes[arm], f'actual policy hash mismatch for {arm}')
        targets[arm] = dict(audit_target(arm, actual_hash, probes, wanted, inverse, denominators),
                            probe_histogram_sha256=histogram_hash)
        print(json.dumps(dict(completed_target=arm, completed_targets=len(targets), total_targets=len(models))), flush=True)

    result = dict(format='zoom8-common-probes-v1', freeze=str(freeze_path), freeze_sha256=sha(freeze_path),
                  probe_histogram_sha256=histogram_hash, average_nonuniform_tv_threshold=0.01, targets=targets,
                  scope='Observational audit on the anchor policy’s synthetic field decision histogram. Pooled unique queries retain field identity.',
                  fallback='In these pure-average exports, raw missing keys and empty averages use uniform fallback.',
                  current_tv_scope='Decision-weighted mean on present raw rows. Positive regret matching, with uniform when no slot is positive.',
                  average_tv_scope='Decision-weighted mean using normalized raw average weights on average-positive rows.',
                  interpretation='Zero regrets can arise from cancellation or rounding. Positive or nonuniform average weights alone establish neither learning quality nor expected value.')
    write_new(output, result)
    print(json.dumps(dict(output=str(output), completed_targets=len(targets))), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_jsonl')
    parser.add_argument('anchor_export')
    parser.add_argument('output_json')
    arguments = parser.parse_args()
    main(arguments.native_jsonl, arguments.anchor_export, arguments.output_json)
