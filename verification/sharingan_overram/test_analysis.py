import unittest
from unittest.mock import patch
import json
from pathlib import Path
import tempfile
from . import analysis


class AnalysisTests(unittest.TestCase):
    def test_phase_counter_interval_does_not_claim_exact_delivery_time(self):
        rows=[{'epoch':i,'counts':{'x':i*10}} for i in (0,5,10,15)]
        value=analysis.counter_interval(rows,2,12,'x')
        self.assertEqual(value['lower'],50)
        self.assertEqual(value['upper'],150)
        self.assertFalse(value['exact'])

    def test_missing_bracket_remains_unknown(self):
        self.assertIsNone(analysis.counter_interval([{'epoch':5,'counts':{'x':2}}],0,8,'x'))

    def test_no_double_counting_process_and_file_scopes(self):
        counts={'disk.read.target_process.bytes':100,
                'disk.read.target_process.target_file.bytes':90,
                'disk.read.target_process.unknown_file.bytes':10}
        self.assertEqual(analysis.process_disk_read(counts),100)

    def test_absent_or_reset_counter_is_unknown(self):
        self.assertIsNone(analysis.process_disk_read({}))
        self.assertIsNone(analysis.counter_interval([{'epoch':0,'counts':{}},{'epoch':5,'counts':{}}],1,4,'x'))
        self.assertIsNone(analysis.counter_interval([{'epoch':0,'counts':{'x':10}},
            {'epoch':5,'counts':{'x':5}}],1,4,'x'))

    def run_case(self, mutate=None):
        # Proof routines have separate byte-level tests. Exercise classification
        # using structurally complete artifacts and controlled verified proofs.
        latency={'operations':1,'p95_ns_upper_bound':1000,'p99_ns_upper_bound':1000}
        stage=dict(pass_number=1,status='complete',queries=1,unique_pages=1,
            elapsed_seconds=1800,total_query_throughput_per_second=1,
            query_end_to_end=latency,stage_start_unix_ms=1000,stage_end_unix_ms=1801000,
            bitmap_path='pages.bitmap',ordered_pages_u32le_path='order')
        stages=[]
        for number in (1,2):
            value=dict(stage);value.pop('pass_number');value['pass']=number;stages.append(value)
        native={'status':'complete','stages':stages}
        execution={'guard_result':{'returncode':0,'stop_reason':None},
            'collector_returncode':0,'failure':None,'cleanup':{'removed':True}}
        trace={k:0 for k in ('events_lost','log_buffers_lost','realtime_buffers_lost',
                              'callback_errors','process_trace_status')}
        final={'kind':'final','utc':'2026-11-24T07:00:00+00:00','trace':trace,
               'counts':{'disk.read.target_process.bytes':1}}
        if mutate:mutate(execution,native,final)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name,value in [('execution.json',execution),('dense-plan.json',{'groups':1}),
                               ('full-trace.summary.json',native)]:
                (root/name).write_text(json.dumps(value),encoding='utf-8')
            (root/'etw.jsonl').write_text(json.dumps(final)+'\n',encoding='utf-8')
            with patch.object(analysis.independent,'verify_stage',return_value={}), \
                    patch.object(analysis.independent,'verify_order_stream',return_value={}):
                return analysis.analyze(root)

    def test_engineering_pass_keeps_download_inconclusive(self):
        result=self.run_case()
        self.assertEqual(result['engineering_workload_verdict'],'PASS')
        self.assertEqual(result['verdict'],'INCONCLUSIVE')
        self.assertFalse(result['download_gate_pass'])

    def test_collector_failure_and_execution_error_cannot_pass(self):
        for mutate in (lambda e,n,f:e.update(collector_returncode=1),
                       lambda e,n,f:e.update(failure='cleanup error')):
            result=self.run_case(mutate)
            self.assertFalse(result['engineering_workload_pass'])
            self.assertEqual(result['engineering_workload_verdict'],'FAIL')

    def test_lost_decode_and_processing_errors_cannot_pass(self):
        for mutate in (lambda e,n,f:f['trace'].update(events_lost=1),
                       lambda e,n,f:f['trace'].update(process_trace_status=1223),
                       lambda e,n,f:f['counts'].update({'decode_error.events':1}),
                       lambda e,n,f:f['counts'].update({'decode_unsupported.events':1})):
            result=self.run_case(mutate)
            self.assertFalse(result['engineering_workload_pass'])
            self.assertEqual(result['engineering_workload_verdict'],'INCONCLUSIVE')

    def test_resource_stop_and_missing_guard_result_are_unknown(self):
        for mutate in (lambda e,n,f:e['guard_result'].update(stop_reason='available_ram_below_4gib'),
                       lambda e,n,f:e.update(guard_result=None)):
            result=self.run_case(mutate)
            self.assertEqual(result['engineering_workload_verdict'],'INCONCLUSIVE')

    def object_rows(self):
        target='\\Device\\Disk1\\dense.plcp'
        rows=[]
        for instant in (0,5,10,15):
            objects=[{'file_object':'0x10','category':'unknown_file',
                      'observed_name':None,'counts':{'disk_read_bytes':instant*10,
                                                    'hardfault_events':instant}}]
            rows.append({'kind':'window','epoch':instant,'target_objects':objects})
        rows[-1]['kind']='final'
        rows[-1]['aggregate']={'target_nt_path':target}
        rows[-1]['target_objects'][0].update(category='target_file',observed_name={'name':target})
        return rows,target

    def test_late_rundown_joins_prior_unknown_windows_conservatively(self):
        rows,target=self.object_rows()
        result=analysis.retrospective_file_windows(rows)
        self.assertEqual(result['target_object_ids'],['0x10'])
        interval=analysis.counter_interval(result['windows'],2,12,'disk_read_bytes')
        self.assertEqual((interval['lower'],interval['upper']),(50,150))
        self.assertFalse(interval['exact'])
        self.assertIn('unobserved FileObject reuse',result['name_join_caveat'])
        self.assertEqual(rows[0]['target_objects'][0]['category'],'unknown_file')

    def test_unknown_ambiguous_and_invalid_final_ids_are_excluded(self):
        rows,target=self.object_rows()
        for identity,category in [('0x20','unknown_file'),('0x30','ambiguous_reused_object'),
                                  ('not-a-pointer','target_file')]:
            rows[-1]['target_objects'].append({'file_object':identity,'category':category,
                'observed_name':{'name':target} if category!='unknown_file' else None,
                'counts':{'disk_read_bytes':999999}})
        result=analysis.retrospective_file_windows(rows)
        self.assertEqual(result['target_object_ids'],['0x10'])
        self.assertEqual(result['windows'][-1]['counts']['disk_read_bytes'],150)
        self.assertEqual(result['invalid_final_object_ids'],1)

    def test_earlier_name_conflict_cannot_be_relabelled_by_final_snapshot(self):
        rows,target=self.object_rows()
        rows[1]['target_objects'][0].update(category='other_file',
            observed_name={'name':'\\Device\\Disk1\\another.plcp'})
        result=analysis.retrospective_file_windows(rows)
        self.assertFalse(result['available']);self.assertEqual(result['windows'],[])
        self.assertEqual(result['excluded_object_ids'],['0x10'])

    def test_absent_final_or_unknown_target_name_stays_unknown(self):
        rows,target=self.object_rows()
        self.assertFalse(analysis.retrospective_file_windows(rows[:-1])['available'])
        rows[-1].pop('aggregate')
        self.assertFalse(analysis.retrospective_file_windows(rows)['available'])

    def test_duplicate_or_negative_object_counter_cannot_be_used(self):
        rows,target=self.object_rows()
        rows[0]['target_objects'][0]['counts']['disk_read_bytes']=-1
        self.assertFalse(analysis.retrospective_file_windows(rows)['available'])
        rows,target=self.object_rows()
        rows[0]['target_objects'].append(dict(rows[0]['target_objects'][0]))
        self.assertFalse(analysis.retrospective_file_windows(rows)['available'])


if __name__=='__main__':unittest.main()
