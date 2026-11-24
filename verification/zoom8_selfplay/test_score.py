"""Small synthetic file fixtures only; these are not playing-strength evidence."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .score import RECORD, digest, mix_keys, provenance, read_state, native_statistics, main


class NativeIndependentScoring(unittest.TestCase):
    def test_three_checkpoint_curve_keeps_last_step_separate_from_endpoint_gain(self):
        arrays={}
        for seed in (11,22,33):
            for stage,value in ((200000,0.),(750000,2.),(1000000,3.)):
                arrays[f'seed-{seed}/average-dense-{stage}.bin']=np.full((3,2,8),value)
        result=native_statistics(arrays)
        last=[r for r in result['adjacent_learning_steps']if r['name']=='equal_seed_mixture:average-dense-1000000 minus average-dense-750000']
        self.assertEqual(len(last),1)
        self.assertEqual(last[0]['overall']['ci95'],[100,100])
        self.assertEqual(last[0]['overall']['independent_deal_clusters'],2)
        endpoint=next(r for r in result['early_late']if r['name'].startswith('equal_seed_mixture'))
        self.assertEqual(endpoint['overall']['net_bb100'],300)

    def test_shared_deck_covariance_and_real_marginal_tails(self):
        first=np.broadcast_to(np.array([-2.,2.])[None,:,None],(3,2,8)).copy()
        result=native_statistics({'seed-11/average-50000.bin':first,'seed-22/average-50000.bin':-first})
        mixture=result['policies']['equal_seed_mixture:average-50000']
        self.assertEqual(mixture['overall']['independent_deal_clusters'],2)
        self.assertEqual(mixture['overall']['se_bb100'],0)
        self.assertEqual(mixture['tails']['cvar10_bb'],-2)
        self.assertEqual(mixture['tails']['worst_hand_bb'],-2)
        self.assertEqual(result['policies']['seed-11/average-50000.bin']['overall']['se_bb100'],200)
        self.assertIn('normal 95%',result['interval_method'])

    def test_modes_and_density_comparisons_stay_separate(self):
        arrays={}
        for seed in (11,22,33):
            for mode,offset in (('average',99),('average-base',0),('average-dense',1)):
                for iteration in (50000,200000):
                    arrays[f'seed-{seed}/{mode}-{iteration}.bin']=np.full((3,2,8),offset+(2 if iteration==200000 else 0),dtype=float)
        result=native_statistics(arrays)
        self.assertEqual(len(result['averaging_density_comparisons']),8)
        for comparison in result['averaging_density_comparisons']:
            self.assertEqual(comparison['overall']['ci95'],[100,100])
            self.assertEqual(comparison['overall']['independent_deal_clusters'],2)
        for name,mixture in result['seed_mixtures'].items():
            mode=name.split(':')[1].rsplit('-',1)[0]
            self.assertEqual(len(mixture['members']),3)
            self.assertTrue(all(f'/{mode}-'in arm for arm in mixture['members']))
        self.assertEqual(len(result['early_late']),12)

    def test_summary_only_still_requires_hash_integrity_and_never_opens_models(self):
        arm='seed-11/average-50000.bin'
        records=[dict(type='protocol',models=[arm],model_sha256={arm:'a'*64},clusters_per_field=2)]
        for field in ('rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag'):
            for cluster in range(2):records.append(dict(type='cluster',field=field,cluster=cluster,arm=arm,returns_original_bb=[cluster]*8))
        records.append(dict(type='model_integrity',arm=arm,sha256='a'*64,unchanged_after_evaluation=True))
        with tempfile.TemporaryDirectory()as tmp,patch('verification.zoom8_selfplay.score.provenance',side_effect=RuntimeError('must not load'))as audit:
            source=Path(tmp)/'native.jsonl';output=Path(tmp)/'summary.json'
            source.write_text(''.join(json.dumps(r)+'\n'for r in records))
            result=main(source,output,summary_only=True)
            audit.assert_not_called()
            self.assertFalse(result['raw_provenance_audit']['repeated'])
            source.write_text(''.join(json.dumps(r)+'\n'for r in records[:-1]))
            with self.assertRaises(AssertionError):main(source,Path(tmp)/'invalid.json',summary_only=True)


class RawPolicyScoring(unittest.TestCase):
    def fixture(self, root, mode):
        checkpoint=root/'checkpoint-20';checkpoint.mkdir()
        queries=[dict(field='rank_price_tree',history=i+50,bucket=i,street=0 if i<2 else 1,n_actions=2,count=3) for i in range(4)]
        keys=mix_keys([q['history']for q in queries],[q['bucket']for q in queries])
        records=np.zeros(4,dtype=RECORD)
        # Preflop average / empty-current; postflop snapshot / empty-uniform.
        for i,(off,avg) in enumerate([(0,1),(4,1),(8,0),(10,0)]):
            records[i]=(keys[i],off,2,avg)
        arena=np.array([4,1,2,3, 4,1,0,0, 2,1, -2,-3],dtype='<i4')
        raw=checkpoint/'blueprint.bin'
        raw.write_bytes(struct.pack('<8sQQ',b'PLBP4\0\0\0',4,len(arena))+records.tobytes()+arena.tobytes())
        snap=checkpoint/'snapshots.sum'
        values=np.zeros(len(arena),dtype='<u2');values[8:10]=[10,20]
        snap.write_bytes(struct.pack('<8sQQQ',b'PLSA1\0\0\0',1,len(arena),len(arena))+values.tobytes())
        committed=dict(checkpoint_sha256=digest(raw),snapshot_sha256=digest(snap))
        (checkpoint/'complete.json').write_text(json.dumps(committed))
        policy=root/f'policy-{mode}.bin';policy.write_bytes(b'synthetic exporter fixture')
        sidecar=dict(mode=mode,source=str(checkpoint),iteration=20,policy_sha256=digest(policy),**committed)
        Path(str(policy)+'.export.json').write_text(json.dumps(sidecar))
        return policy,queries,raw

    def test_raw_average_and_current_are_distinguished(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'upstream_average_or_current')
            result=provenance(str(policy),queries,digest(policy))
            counts={r['street']:r['counts']for r in result['groups']}
            self.assertEqual(counts[0],dict(queries=6,AVERAGE_BLUEPRINT=3,AVERAGE_EMPTY_CURRENT=3))
            self.assertEqual(counts[1],dict(queries=6,AVERAGE_BLUEPRINT=3,AVERAGE_EMPTY_UNIFORM=3))
            self.assertTrue(result['evaluation_export_hash_bound'])

    def test_average_only_does_not_claim_current_strategy(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'average_or_uniform')
            result=provenance(str(policy),queries,digest(policy))
            self.assertTrue(all('AVERAGE_EMPTY_CURRENT'not in r['counts']for r in result['groups']))

    def test_fold_runtime_labels_empty_average_and_keeps_missing_separate(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'average_or_uniform')
            queries.append(dict(field='rank_price_tree',history=999,bucket=999,street=1,n_actions=2,count=2))
            result=provenance(str(policy),queries,digest(policy),'fold_free_check')
            counts={r['street']:r['counts']for r in result['groups']}
            self.assertEqual(counts[0]['AVERAGE_EMPTY_FOLD_FREE_CHECK'],3)
            self.assertEqual(counts[1]['KEY_MISSING'],2)
            fallback={r['street']:r['counts']for r in result['runtime_fallback_groups']}
            self.assertEqual(fallback[1],dict(KEY_MISSING=2,EMPTY_EXPORT_WEIGHT=3))

    def test_upstream_positive_uniform_export_is_not_intercepted_by_fold(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'upstream_average_or_current')
            result=provenance(str(policy),queries,digest(policy),'fold_free_check')
            self.assertFalse(result['runtime_fallback_groups'])
            self.assertTrue(all('AVERAGE_EMPTY_FOLD_FREE_CHECK'not in r['counts']for r in result['groups']))

    def test_corrupted_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,raw=self.fixture(Path(tmp),'average_or_uniform')
            with raw.open('r+b')as f:f.seek(-1,2);f.write(b'!')
            with self.assertRaises(AssertionError):provenance(str(policy),queries,digest(policy))

    def test_out_of_bounds_slot_rejected_independently(self):
        with tempfile.TemporaryDirectory()as tmp:
            _,_,raw=self.fixture(Path(tmp),'average_or_uniform')
            with raw.open('r+b')as f:f.seek(24+8);f.write(struct.pack('<Q',2**64-1))
            with self.assertRaises(AssertionError):read_state(raw)


if __name__=='__main__':unittest.main()
