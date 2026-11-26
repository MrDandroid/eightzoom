import unittest
from . import audit_growth500k as a

class WholeExperimentAudit(unittest.TestCase):
    def test_guard_kill_without_controller_outputs_still_produces_inconclusive(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=Path(folder)
            for name,value in [('budget.json',{'deadline':a.DEADLINE,'authorization':a.AUTHORIZATION}),
                ('guard-stop.json',{'reason':'14GiB RSS stop'})]:
                (root/name).write_text(json.dumps(value))
            with patch.object(a,'ROOT',root):a.run()
            value=json.loads((root/'independent-result.json').read_bytes())
            self.assertEqual(value['conclusion'],'INCONCLUSIVE')
    def test_earlier_build_growth_is_part_of_cumulative_charge(self):
        self.assertEqual(a.required_charge(prior_roots=10,current=3,current_build=8,earliest_build_baseline=6),15)
    def test_underpowered_or_late_frozen_final_cannot_be_certified(self):
        f=dict(clusters=8192,stages=[200000,300000,500000],seeds=[11,22,33],final_deck_seed=a.FINAL)
        a.verify_freeze(f,8192,first_final_epoch=100,freeze_mtime=99)
        with self.assertRaises(ValueError):a.verify_freeze(f|{'clusters':512},8192,100,99)
        with self.assertRaises(ValueError):a.verify_freeze(f,8192,100,101)
    def test_primary_pass_cannot_hide_marginal_regression(self):
        self.assertEqual(a.combined('PASS','FAIL'),'FAIL')
        self.assertEqual(a.combined('PASS','INCONCLUSIVE'),'INCONCLUSIVE')
        self.assertEqual(a.combined('PASS','PASS'),'PASS')
    def test_every_sample_must_stay_within_physical_disk_limit(self):
        b={'new_bytes_max':20,'disk_min':80}
        a.verify_disk_samples([{'added_bytes':19,'free_disk':81}],b)
        with self.assertRaises(ValueError):a.verify_disk_samples([{'added_bytes':21,'free_disk':81}],b)
        with self.assertRaises(ValueError):a.verify_disk_samples([{'added_bytes':19,'free_disk':79}],b)
    def test_500k_requires_actual300k_resume_and_preserves_all_raw_proofs(self):
        old=dict(seed=11,completed_boundary=300000,profile={},game={},sizing={},native_config_sha256='frozen',
            snapshots=[{'boundary':i*1000} for i in range(1,301)],raw_proofs={'200000':{'sha256':'a'},'300000':{'sha256':'b'}})
        new=old|dict(completed_boundary=500000,snapshots=old['snapshots']+[{'boundary':i*1000} for i in range(301,501)],
            last_session=dict(resume_from=300000,additional_iterations=200000),runtime_allocation_slots=1<<28,
            storage_archive={'verified_snapshots':500})
        a.verify_lineage(old,new,11)
        new['last_session']['resume_from']=200000
        with self.assertRaises(ValueError):a.verify_lineage(old,new,11)

if __name__=='__main__':unittest.main()
