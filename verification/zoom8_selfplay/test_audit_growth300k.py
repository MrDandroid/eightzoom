import unittest
import json,hashlib
import numpy as np
from . import audit_growth300k as a

class IndependentAdjudication(unittest.TestCase):
    def test_reference_reserialization_preserves_full_content_and_both_hash_bindings(self):
        old=b'{"seed":11,"completed_boundary":200000}'
        copied=json.dumps(json.loads(old),indent=2).encode()
        digest=lambda b:hashlib.sha256(b).hexdigest()
        a.verify_reference(copied,old,digest(copied),digest(old))
        changed=b'{"seed":22,"completed_boundary":200000}'
        with self.assertRaises(ValueError):a.verify_reference(changed,changed,digest(changed),digest(old))
    def test_resource_certificate_charges_retry_and_requires_continuous_monitor(self):
        budget=dict(rss_max=14,available_min=4,new_bytes_max=20)
        completion=dict(epoch=10)
        watchdog=dict(finished_epoch=10.1)
        samples=[dict(epoch=9,tree_rss_including_controller=11,available_ram=8,stop=None)]
        a.verify_resources(budget,completion,watchdog,samples,19)
        with self.assertRaises(ValueError):a.verify_resources(budget,completion,watchdog,samples,21)
        with self.assertRaises(ValueError):a.verify_resources(budget,completion,watchdog,[samples[0]|{'epoch':1}],19)
    def test_completion_cannot_escape_deadline_between_watchdog_polls(self):
        with self.assertRaises(ValueError):a.verify_completion({'deadline':100}, {'epoch':100})
        a.verify_completion({'deadline':100}, {'epoch':99})
    def test_lineage_cannot_be_replaced_by_a_self_consistent_export(self):
        old=dict(seed=11,completed_boundary=200000,profile={},game={},sizing={},
            snapshots=[{'boundary':i*1000} for i in range(1,201)],raw_proofs={'200000':{'sha256':'frozen'}})
        new=old|dict(completed_boundary=300000,snapshots=old['snapshots']+[{'boundary':i*1000} for i in range(201,301)],
            last_session=dict(resume_from=200000,additional_iterations=100000),runtime_allocation_slots=1<<28,
            storage_archive={'verified_snapshots':300})
        a.verify_lineage(old,new,11)
        new['raw_proofs']={'200000':{'sha256':'substitute'}}
        with self.assertRaises(ValueError):a.verify_lineage(old,new,11)
    def test_admission_stop_without_final_data_is_inconclusive(self):
        value=a.incomplete_result({'conclusion':'INCONCLUSIVE','reason':'cannot fit remaining seeds'})
        self.assertEqual(value['conclusion'],'INCONCLUSIVE')
        self.assertFalse(value['full_formal_data_validated'])
        with self.assertRaises(ValueError):a.incomplete_result({'conclusion':'PASS'})
    def test_independent_rawtick_gate_rejects_forged_aggregate_pass(self):
        early=np.zeros((3,3,8,8),dtype=np.int64)
        late=np.full_like(early,200);late[:,0]=-200
        with self.assertRaises(ValueError):
            a.verify_verdict(early,late,np.zeros((3,8,8),dtype=np.int64),
                {'conclusion':'PASS','growth_evidence_pass':True,'quality_promotion_pass':True})
    def test_independent_rawtick_gate_accepts_consistent_pass(self):
        early=np.zeros((3,3,8,8),dtype=np.int64);late=np.full_like(early,200)
        value=a.verify_verdict(early,late,np.zeros((3,8,8),dtype=np.int64),
            {'conclusion':'PASS','growth_evidence_pass':True,'quality_promotion_pass':True})
        self.assertEqual(value['conclusion'],'PASS')
    def test_fold_control_failure_cannot_be_hidden_by_growth(self):
        early=np.zeros((3,3,8,8),dtype=np.int64);late=np.full_like(early,200)
        with self.assertRaises(ValueError):
            a.verify_verdict(early,late,np.full((3,8,8),400,dtype=np.int64),
                {'conclusion':'PASS','growth_evidence_pass':True,'quality_promotion_pass':True})

if __name__=='__main__':unittest.main()
