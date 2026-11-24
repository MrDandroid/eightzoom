"""Common-query audit tests with two deal IDs and tiny binary fixtures."""

import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from .campaign import sha
from .score import FIELDS, RECORD, mix_keys


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


class CommonProbes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.native = self.root / 'resource-target-native.jsonl'
        self.output = self.root / 'audit.json'
        self.freeze = self.root / 'audit.json.freeze.json'
        self.models = []
        self.stage = {}
        for seed in (11, 22, 33):
            for stage in (200000, 750000):
                policy = self.root / f'seed-{seed}' / f'average-dense-{stage}.bin'
                self.models.append(policy)
                self.stage[policy] = stage
                self.write_bundle(policy)
        self.anchor = self.models[1]
        self.records = self.native_records()

    def write_bundle(self, policy, *, wrong_n=False, wrong_street=False, pre_average=(4, 4)):
        stage = self.stage[policy]
        checkpoint = policy.parent / f'checkpoint-{stage}'
        checkpoint.mkdir(parents=True, exist_ok=True)
        policy.write_bytes(f'fixture export {policy}'.encode())
        keys = mix_keys([100, 101, 102], [0, 0, 0])
        shapes = [(0, 2, 1), (4, 2, 1), (8, 2, 0)]
        arena = [0, 0, *pre_average, -4, -1, 0, 0, 0, 4]
        if wrong_n:
            shapes[-1] = (8, 3, 0)
            arena.append(1)
        if wrong_street:
            shapes[-1] = (8, 2, 1)
            arena.extend([1, 1])
        if stage == 200000:
            # The same weighted queries encounter different coverage.
            arena[2:4] = [0, 0]
        rows = np.array([(key, *shape) for key, shape in zip(keys, shapes)], dtype=RECORD)
        raw = checkpoint / 'blueprint.bin'
        raw.write_bytes(struct.pack('<8sQQ', b'PLBP4\0\0\0', 3, len(arena))
                        + rows.tobytes() + np.array(arena, dtype='<i4').tobytes())
        snap = checkpoint / 'snapshots.sum'
        values = [0] * len(arena)
        values[8:10] = [1, 3]
        snap.write_bytes(struct.pack('<8sQQQ', b'PLSA1\0\0\0', 1, len(arena), len(arena))
                         + np.array(values, dtype='<u2').tobytes())
        marker = dict(iteration=stage, seed=int(policy.parent.name.split('-')[1]), teacher_used=False,
                      checkpoint_sha256=sha(raw), snapshot_sha256=sha(snap))
        write_json(checkpoint / 'complete.json', marker)
        write_json(self.sidecar(policy), dict(format='zoom8-export-provenance-v1',
                   source=str(checkpoint), mode='average_or_uniform', policy_sha256=sha(policy), **marker))

    def sidecar(self, policy):
        return policy.with_suffix('.bin.export.json')

    def native_records(self):
        paths = [str(p) for p in self.models]
        hashes = {str(p): sha(p) for p in self.models}
        yield dict(type='protocol', version='zoom8-independent-synthetic-v1', fields=3,
                   hero_rotations=8, original_bb_ticks=200, deck_seed=6060797,
                   clusters_per_field=2, models=paths, model_sha256=hashes,
                   unknown_policy='uniform', shape_mismatch_is_fatal=True)
        for arm in paths + ['uniform', 'fold_free_check']:
            early = '-200000.bin' in arm
            late = '-750000.bin' in arm
            model = early or late
            decisions = [0] * 4
            matched = [0] * 4
            missing = [0] * 4
            empty = [0] * 4
            queries = []
            for field, name in enumerate(FIELDS):
                items = [(street, 500 + 4 * field + street, 1, 'KEY_MISSING') for street in range(4)]
                if field == 0:
                    first = 'EMPTY_EXPORT_WEIGHT' if early else 'MATCHED_EXPORT_WEIGHT'
                    items += [(0, 100, 3, first), (0, 100, 2, 'NONPOSITIVE_NONZERO_EXPORT_WEIGHT'),
                              (0, 101, 7, 'EMPTY_EXPORT_WEIGHT'), (1, 102, 13, 'MATCHED_EXPORT_WEIGHT')]
                per_field = [[0] * 4 for _ in range(4)]
                for street, history, count, source in items:
                    per_field[0][street] += count
                    if model:
                        if source == 'KEY_MISSING':
                            per_field[2][street] += count
                        else:
                            per_field[1][street] += count
                            per_field[3][street] += count if source != 'MATCHED_EXPORT_WEIGHT' else 0
                        queries.append(dict(type='source_query', arm=arm, field=field, street=street,
                                            history=history, bucket=0, n_actions=2, count=count, query_source=source))
                for summation, values in zip((decisions, matched, missing, empty), per_field):
                    for street, value in enumerate(values):
                        summation[street] += value
                for cluster in range(2):
                    d, m, k, e = per_field if cluster == 0 else [[0] * 4] * 4
                    yield dict(type='cluster', arm=arm, field=name, cluster=cluster, complete_hands=8,
                               illegal_count=0, conservation_failures=0, shape_mismatch_by_street=[0] * 4,
                               hero_decisions_by_street=d, matched_by_street=m, missing_by_street=k,
                               empty_export_weights_by_street=e)
            yield from queries
            yield dict(type='summary', arm=arm, complete_hands=48, illegal_count=0, conservation_failures=0,
                       accepted=True, shape_mismatch_is_fatal=True, shape_mismatch_by_street=[0] * 4,
                       unknown_policy='uniform', unknown_policy_applies=model, hero_decisions_by_street=decisions,
                       matched_by_street=matched, missing_by_street=missing, empty_export_weights_by_street=empty)
            if model:
                yield dict(type='model_integrity', arm=arm, sha256=hashes[arm], unchanged_after_evaluation=True)

    def audit(self, *, expected_clusters=2):
        from .common_probes import main

        self.native.write_text(''.join(json.dumps(row) + '\n' for row in self.records), encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            return main(self.native, self.anchor, self.output, expected_clusters=expected_clusters)

    def mutate_native(self, kind, modify, *, arm=None):
        self.records = list(self.native_records())
        index = next(i for i, r in enumerate(self.records) if r['type'] == kind
                     and (arm is None or r.get('arm') == str(arm)))
        modify(self.records, index)

    def test_same_weighted_denominators_show_distinct_average_and_regret_coverage(self):
        result = self.audit()
        frozen = json.loads(self.freeze.read_bytes())
        self.assertEqual(frozen['source_sha256'], sha(self.native))
        self.assertEqual(frozen['anchor_sha256'], sha(self.anchor))
        self.assertEqual(set(result['targets']), {str(p) for p in self.models})
        self.assertEqual(frozen['query_visits'], 37)
        self.assertEqual(frozen['unique_abstract_queries'], 15)
        for target in result['targets'].values():
            self.assertEqual(target['probe_histogram_sha256'], frozen['probe_histogram_sha256'])
            groups = target['groups']
            self.assertEqual(len(groups), 16)
            self.assertEqual([(g['query_visits'], g['unique_abstract_queries']) for g in groups],
                             [(g['query_visits'], g['unique_abstract_queries']) for g in frozen['groups']])
        target = result['targets'][str(self.anchor)]
        groups = {(g['field'], g['street']): g for g in target['groups']}
        pre = groups[(FIELDS[0], 0)]
        self.assertEqual([pre[k] for k in ('query_visits', 'unique_abstract_queries', 'KEY_MISSING',
                         'AVERAGE_EMPTY', 'AVERAGE_POSITIVE', 'AVERAGE_NEAR_UNIFORM', 'AVERAGE_NONUNIFORM',
                         'CURRENT_ALL_ZERO', 'CURRENT_NONZERO', 'CURRENT_HAS_POSITIVE')],
                         [13, 3, 1, 7, 5, 5, 0, 5, 7, 0])
        self.assertEqual(pre['average_tv_weighted_mean'], 0)
        self.assertEqual(pre['current_tv_weighted_mean_present'], 0)
        flop = groups[(FIELDS[0], 1)]
        self.assertEqual(flop['AVERAGE_NONUNIFORM'], 13)
        self.assertEqual(flop['CURRENT_HAS_POSITIVE'], 13)
        self.assertEqual(flop['average_tv_weighted_mean'], .25)
        self.assertEqual(flop['current_tv_weighted_mean_present'], .5)
        self.assertEqual(groups[('pooled', 1)]['KEY_MISSING'], 3)
        early = result['targets'][str(self.models[0])]['groups'][0]
        self.assertEqual(early['AVERAGE_POSITIVE'], 0)
        self.assertEqual(early['AVERAGE_EMPTY'], 12)
        self.assertIsNone(early['average_tv_weighted_mean'])

    def test_wrong_action_count_stops_after_freeze(self):
        self.write_bundle(self.models[0], wrong_n=True)
        with self.assertRaisesRegex(ValueError, 'n_actions'):
            self.audit()
        self.assertTrue(self.freeze.is_file())
        self.assertFalse(self.output.exists())

    def test_with_avg_street_mismatch_stops_after_freeze(self):
        self.write_bundle(self.models[0], wrong_street=True)
        with self.assertRaisesRegex(ValueError, 'with_avg'):
            self.audit()
        self.assertFalse(self.output.exists())

    def test_duplicate_cluster_is_rejected(self):
        self.mutate_native('cluster', lambda rows, i: rows.insert(i, rows[i]))
        with self.assertRaisesRegex(ValueError, 'duplicate.*cluster'):
            self.audit()

    def test_average_tv_threshold_is_inclusive(self):
        self.write_bundle(self.anchor, pre_average=(49, 51))
        result = self.audit()
        pre = result['targets'][str(self.anchor)]['groups'][0]
        self.assertEqual(pre['AVERAGE_NONUNIFORM'], 5)
        self.assertEqual(pre['AVERAGE_NEAR_UNIFORM'], 0)
        self.assertEqual(pre['average_tv_weighted_mean'], 0.01)

    def test_duplicate_source_query_is_rejected(self):
        self.mutate_native('source_query', lambda rows, i: rows.insert(i, rows[i]), arm=self.anchor)
        with self.assertRaisesRegex(ValueError, 'duplicate source_query'):
            self.audit()

    def test_incomplete_control_clusters_are_rejected(self):
        self.mutate_native('cluster', lambda rows, i: rows.pop(i), arm='uniform')
        with self.assertRaisesRegex(ValueError, 'incomplete clusters'):
            self.audit()

    def test_incomplete_anchor_weights_are_rejected(self):
        self.mutate_native('source_query', lambda rows, i: rows.pop(i), arm=self.anchor)
        with self.assertRaisesRegex(ValueError, 'source_query decision'):
            self.audit()

    def test_trailing_json_null_is_rejected(self):
        self.records = [*self.native_records(), None]
        with self.assertRaisesRegex(ValueError, 'trailing native record'):
            self.audit()

    def test_protocol_cluster_count_must_match_expected(self):
        with self.assertRaisesRegex(ValueError, 'protocol cluster count'):
            self.audit(expected_clusters=8192)

    def test_model_integrity_must_bind_protocol_hash(self):
        self.mutate_native('model_integrity', lambda rows, i: rows[i].update(sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'integrity.*hash'):
            self.audit()

    def test_actual_export_must_match_protocol_hash(self):
        self.records = list(self.native_records())
        self.models[-1].write_bytes(b'changed after native evaluation')
        with self.assertRaisesRegex(ValueError, 'actual policy hash'):
            self.audit()
        self.assertFalse(self.output.exists())

    def test_sidecar_mode_must_be_pure_average(self):
        path = self.sidecar(self.models[0])
        metadata = json.loads(path.read_bytes())
        metadata['mode'] = 'upstream_average_or_current'
        write_json(path, metadata)
        with self.assertRaisesRegex(ValueError, 'sidecar mode'):
            self.audit()

    def test_sidecar_source_must_be_actual_checkpoint_directory(self):
        path = self.sidecar(self.models[0])
        metadata = json.loads(path.read_bytes())
        metadata['source'] = str(self.models[2].parent / 'checkpoint-200000')
        write_json(path, metadata)
        with self.assertRaisesRegex(ValueError, 'sidecar source'):
            self.audit()

    def test_snapshot_bytes_must_match_committed_hash(self):
        snapshot = self.models[0].parent / 'checkpoint-200000' / 'snapshots.sum'
        snapshot.write_bytes(snapshot.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'snapshot hash'):
            self.audit()

    def test_existing_output_is_preserved(self):
        self.output.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            self.audit()
        self.assertEqual(self.output.read_bytes(), b'existing')
        self.assertFalse(self.freeze.exists())
