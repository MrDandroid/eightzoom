import copy
import json
from pathlib import Path
import tempfile
import unittest
from . import score_league

SOURCES=('positive','empty','missing','shape','uniform','fold_free_check')

def source_rows(arm,total):
    rows=[dict.fromkeys(SOURCES,0)for _ in range(4)]
    rows[0][arm if arm in ('uniform','fold_free_check')else'positive']=total
    return rows


def fixture():
    fields=['reference_seed_11','reference_seed_22','reference_seed_33']
    models=[f'seed-{s}/average-dense-{n}.bin'for s in (11,22,33)for n in (200000,750000)]
    references={field:f'seed-{s}/average-dense-200000.bin'for field,s in zip(fields,(11,22,33))}
    arms=['uniform','fold_free_check',*models]
    protocol=dict(type='protocol',fields=fields,models=models,references=references,controls=arms[:2],
        model_sha256={a:str(i+1)*64 for i,a in enumerate(models)},clusters_per_field=2,deck_seed=6060827,
        configuration={'game':{'bb':200,'sb':100,'players':8,'stacks':[40000]*8,
            'rake_bps':500,'cap_bb':5,'rake_preflop':False}},teacher_used=False)
    rows=[protocol]
    for field in fields:
        for arm in arms:
            for cluster in range(2):
                value=200 if arm.endswith('-750000.bin')else 0
                ticks=[value]*8
                rows.append(dict(type='cluster',arm=arm,field=field,cluster=cluster,returns_ticks=ticks,
                    returns_original_bb=[v/200 for v in ticks],rake_ticks=[0]*8,
                    illegal_count=0,conservation_failures=0,shape_mismatch_count=0,
                    hero_decisions_by_street=[8,0,0,0],opponent_decisions_by_street=[56,0,0,0],
                    hero_source_counts_by_street=source_rows(arm,8),
                    opponent_source_counts_by_street=source_rows('model',56)))
    rows.append(dict(type='summary',complete_hands=3*8*2*8,illegal_count=0,conservation_failures=0,
        shape_mismatch_count=0,selfplay_identity_checked_clusters=6,selfplay_identity_errors=0,accepted=True))
    for role in ('hero','opponent'):
        rows[-1][role+'_decisions_by_street']=[sum(r[role+'_decisions_by_street'][s]for r in rows if r['type']=='cluster')for s in range(4)]
        rows[-1][role+'_source_counts_by_street']=[{key:sum(r[role+'_source_counts_by_street'][s][key]for r in rows if r['type']=='cluster')for key in SOURCES}for s in range(4)]
    rows.extend(dict(type='model_integrity',arm=a,sha256=protocol['model_sha256'][a],unchanged_after_evaluation=True)for a in models)
    return rows


class HistoricalJudgeScoring(unittest.TestCase):
    def run_rows(self,rows):
        with tempfile.TemporaryDirectory() as tmp:
            raw=Path(tmp)/'raw.jsonl'
            raw.write_text(''.join(json.dumps(r)+'\n'for r in rows))
            return score_league.score(raw)

    def test_common_deck_mixture_counts_clusters_not_seats_fields_or_seeds(self):
        data=self.run_rows(fixture())
        self.assertEqual(data['independent_deal_clusters'],2)
        self.assertEqual(data['pooled_late_minus_early']['overall']['net_bb100'],100)
        self.assertEqual(data['pooled_late_minus_early']['overall']['ci95'],[100,100])
        self.assertEqual(data['selfplay_identity_independently_checked_clusters'],6)
        self.assertFalse(data['human_strength_evidence'])

    def test_rejects_duplicate_missing_and_corrupt_selfplay_rows(self):
        for problem in ('duplicate','missing','identity','rake'):
            rows=fixture()
            if problem=='duplicate':rows.insert(2,copy.deepcopy(rows[1]))
            elif problem=='missing':rows.pop(1)
            else:
                r=next(r for r in rows if r.get('type')=='cluster'and r['arm']==rows[0]['references'][r['field']])
                if problem=='identity':r['returns_ticks'][0]=200;r['returns_original_bb'][0]=1
                else:r['rake_ticks'][1]=1
            with self.subTest(problem=problem):
                with self.assertRaises(AssertionError):self.run_rows(rows)

    def test_integrity_and_summary_fail_closed(self):
        for problem in ('hash','accepted','illegal'):
            rows=fixture()
            if problem=='hash':rows[-1]['sha256']='2'*64
            else:
                r=next(r for r in rows if r['type']=='summary')
                r['accepted'if problem=='accepted'else'illegal_count']=False if problem=='accepted'else 1
            with self.subTest(problem=problem):
                with self.assertRaises(AssertionError):self.run_rows(rows)

    def test_same_bytes_under_different_path_are_also_selfplay_identity(self):
        rows=fixture();p=rows[0]
        early='seed-11/average-dense-200000.bin';late='seed-11/average-dense-750000.bin'
        p['model_sha256'][late]=p['model_sha256'][early]
        for r in rows:
            if r['type']=='model_integrity'and r['arm']==late:r['sha256']=p['model_sha256'][late]
            elif r['type']=='cluster'and r['arm']==late:r['returns_ticks']=[0]*8;r['returns_original_bb']=[0]*8
            elif r['type']=='summary':r['selfplay_identity_checked_clusters']+=2
        data=self.run_rows(rows)
        self.assertEqual(data['selfplay_identity_independently_checked_clusters'],8)

    def test_decision_source_and_error_counts_cannot_be_missing_or_tampered(self):
        for problem in ('missing','source','negative','illegal','aggregate','wrong_role'):
            rows=fixture();r=next(r for r in rows if r['type']=='cluster'and r['arm'].startswith('seed-'))
            if problem=='missing':del r['hero_source_counts_by_street']
            elif problem=='source':r['hero_source_counts_by_street'][0]['positive']+=1
            elif problem=='negative':r['hero_source_counts_by_street'][0]['positive']=-1
            elif problem=='illegal':r['illegal_count']=1
            elif problem=='aggregate':next(r for r in rows if r['type']=='summary')['hero_decisions_by_street'][0]+=1
            else:
                r['hero_source_counts_by_street'][0]['positive']=0;r['hero_source_counts_by_street'][0]['uniform']=8
            with self.subTest(problem=problem):
                with self.assertRaises(AssertionError):self.run_rows(rows)


if __name__=='__main__':unittest.main()
