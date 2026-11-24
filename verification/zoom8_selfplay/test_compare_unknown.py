"""Synthetic record validation and shared-deck statistics only; no poker simulation."""
import json
from pathlib import Path
import tempfile
import unittest
from .compare_unknown import compare_unknown
from .test_score_cross_teacher import datasets,COMMON,SECOND


def fixture(policy):
    _,rows=datasets((COMMON,SECOND))
    rows[0]['unknown_policy']=policy
    rows[0]['missing_policy']=policy
    totals={}
    for row in rows:
        if row['type']=='cluster':
            arm=row['arm'];baseline=arm in ('uniform','fold_free_check')
            if not baseline:row['missing_by_street']=row['hero_decisions_by_street'].copy()
            for s,n in enumerate(row['hero_decisions_by_street']):
                key=(arm,row['field'],s);totals[key]=totals.get(key,0)+n
            if not baseline:
                # Perfectly shared deck variation; intervention gain has no deck variance.
                seed_sign=1 if 'seed-11'in arm else -1
                row['returns_ticks']=[seed_sign*(400 if row['cluster']else-400)+(200 if policy=='fold_free_check'else 0)]*8
            row['returns_original_bb']=[x/200 for x in row['returns_ticks']]
        elif row['type']=='summary':
            arm=row['arm'];baseline=arm in ('uniform','fold_free_check')
            if not baseline:row['missing_by_street']=row['hero_decisions_by_street'].copy()
            source=('BASELINE_UNIFORM'if arm=='uniform'else'BASELINE_FOLD_FREE_CHECK')if baseline else'KEY_MISSING'
            actions=[]
            for (a,field,s),n in totals.items():
                if a!=arm or not n:continue
                fold=arm=='fold_free_check'or(not baseline and policy=='fold_free_check')
                actions.append(dict(field=field,field_id=rows[0].get('field_names',['rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag']).index(field),street=s,source=source,
                    actions=[n,0,0,0]if fold else[0,n,0,0],decisions=n))
            row.update(unknown_policy=policy,unknown_policy_applies=not baseline,source_actions=actions,
                       action_count_categories=['fold','checkcall','raise','allin'])
    return rows


class UnknownComparisonTests(unittest.TestCase):
    def run_comparison(self,uniform,fold):
        with tempfile.TemporaryDirectory()as directory:
            paths=[]
            for name,rows in (('u',uniform),('f',fold)):
                path=Path(directory)/(name+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n'for r in rows))
                paths.append(path)
            return compare_unknown(*paths)

    def test_shared_deck_intervention_and_mixture_tails_not_smoothed(self):
        result=self.run_comparison(fixture('uniform'),fixture('fold_free_check'))
        mixture=result['comparisons']['equal_seed_mixture:policy-50000']
        self.assertEqual(mixture['overall']['independent_deal_clusters'],2)
        self.assertEqual(mixture['overall']['ci95'],[100,100])
        self.assertEqual(mixture['marginal_tails']['uniform']['cvar10_bb'],-2)
        self.assertEqual(mixture['marginal_tails']['fold_free_check']['cvar10_bb'],-1)
        self.assertEqual(len(mixture['by_source']),3)
        self.assertEqual(len(mixture['by_position']),8)
        self.assertTrue(all(r['actions'][0]==r['decisions']for r in mixture['source_actions']['fold_free_check']))

    def test_baseline_returns_or_diagnostics_conflict_rejected(self):
        for key in ('returns_ticks','hero_decisions_by_street'):
            u=fixture('uniform');f=fixture('fold_free_check')
            next(r for r in f if r['type']=='cluster'and r['arm']=='uniform')[key][0]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):self.run_comparison(u,f)

    def test_internally_consistent_baseline_return_and_rake_intervention_is_rejected(self):
        for kind in ('return','rake'):
            u=fixture('uniform');f=fixture('fold_free_check')
            row=next(r for r in f if r['type']=='cluster'and r['arm']=='uniform')
            if kind=='return':
                row['returns_ticks'][0]+=200;row['returns_original_bb'][0]+=1
            else:
                row['rake_ticks'][0]+=1
                next(r for r in f if r['type']=='summary'and r['arm']=='uniform')['total_rake_ticks']+=1
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'baseline cluster mismatch'):
                self.run_comparison(u,f)

    def test_model_hash_conflict_even_when_internally_bound_is_rejected(self):
        u=fixture('uniform');f=fixture('fold_free_check')
        f[0]['model_sha256'][COMMON]='b'*64
        next(r for r in f if r['type']=='model_integrity'and r['arm']==COMMON)['sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'protocol mismatch'):self.run_comparison(u,f)

    def test_missing_integrity_cluster_or_shape_fails(self):
        for corruption in ('integrity','cluster','shape'):
            u=fixture('uniform');f=fixture('fold_free_check')
            if corruption=='integrity':f=[r for r in f if not(r['type']=='model_integrity'and r['arm']==COMMON)]
            elif corruption=='cluster':del f[1]
            else:next(r for r in f if r['type']=='cluster')['shape_mismatch_by_street'][0]=1
            with self.subTest(corruption=corruption),self.assertRaises(ValueError):self.run_comparison(u,f)

    def test_only_explicit_metadata_may_differ_and_action_counts_must_reconcile(self):
        u=fixture('uniform');f=fixture('fold_free_check');f[0]['trace_output']='new-trace.jsonl'
        self.run_comparison(u,f)
        f[0]['menu_scope']='changed'
        with self.assertRaisesRegex(ValueError,'protocol mismatch'):self.run_comparison(u,f)
        f=fixture('fold_free_check')
        next(r for r in f if r['type']=='summary')['source_actions'][0]['actions'][0]+=1
        with self.assertRaisesRegex(ValueError,'decisions mismatch'):self.run_comparison(u,f)


if __name__=='__main__':unittest.main()
