import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import postrun_cleanup as P


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        self.root, self.data = base/'evidence', base/'owned'
        self.root.mkdir(); self.data.mkdir()
        self.marker = self.data/'.eightzoom-owner.json'
        self.marker.write_text(json.dumps({'session_root': str(self.root)}))
        self.dense = self.data/'dense.plcp'
        self.dense.write_bytes(b'tiny fixture')
        self.execution = {'guard_result': {'end_utc': '2026-11-24T09:00:00Z', 'returncode': 125, 'pid': 41},
                          'cleanup': {'removed': False, 'error': 'captured default mismatch'}}
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def completed(self):
        (self.root/'execution.json').write_text(json.dumps(self.execution))
        (self.root/'target.json').write_text(json.dumps({'pid':42}))

    def cleanup(self, *, data_dir, path):
        self.calls.append((data_dir,path))
        path.unlink()
        return {'removed':True,'path':str(path)}

    def run_once(self, **kwargs):
        return P.cleanup_once(self.root,self.data,self.cleanup,
                              alive=kwargs.pop('alive',lambda pid:False),
                              now=kwargs.pop('now',lambda:100),deadline=200,**kwargs)

    def test_no_deletion_or_writes_before_execution_record(self):
        result=self.run_once()
        self.assertEqual(result['status'],'waiting_execution')
        self.assertTrue(self.dense.exists())
        self.assertEqual(list(self.root.iterdir()),[])
        self.assertEqual(self.calls,[])

    def test_active_native_refuses_cleanup(self):
        self.completed()
        result=self.run_once(alive=lambda pid:pid==42)
        self.assertEqual(result['status'],'recorded_process_active')
        self.assertTrue(self.dense.exists());self.assertEqual(self.calls,[])

    def test_explicit_args_cleanup_and_preserve_execution(self):
        self.completed();original=(self.root/'execution.json').read_bytes()
        result=self.run_once()
        self.assertTrue(result['cleaned']);self.assertTrue(result['owned_directory_removed'])
        self.assertEqual(self.calls,[(self.data,self.dense)])
        self.assertFalse(self.data.exists())
        self.assertEqual((self.root/'execution.json').read_bytes(),original)
        self.assertEqual(result['original_controller_cleanup'],self.execution['cleanup'])

    def test_deadline_and_unconfirmed_guard_refuse_deletion(self):
        self.completed()
        self.assertEqual(self.run_once(now=lambda:200)['status'],'deadline')
        self.execution['guard_result']=None;self.completed()
        self.assertEqual(self.run_once()['status'],'guard_exit_unconfirmed')
        self.assertTrue(self.dense.exists());self.assertEqual(self.calls,[])

    def test_wrong_owner_refuses_deletion(self):
        self.completed();self.marker.write_text(json.dumps({'session_root':'another-session'}))
        with self.assertRaises(ValueError):self.run_once()
        self.assertTrue(self.dense.exists());self.assertEqual(self.calls,[])

    def test_linked_dense_refuses_deletion(self):
        self.completed()
        original=Path.is_symlink
        with patch.object(Path,'is_symlink',lambda path:path==self.dense or original(path)):
            with self.assertRaises(ValueError):self.run_once()
        self.assertTrue(self.dense.exists());self.assertEqual(self.calls,[])

    def test_partial_execution_write_keeps_waiting(self):
        (self.root/'execution.json').write_text('{"guard_result":')
        self.assertEqual(self.run_once()['status'],'waiting_execution')
        self.assertTrue(self.dense.exists());self.assertEqual(self.calls,[])

    def test_unexpected_file_preserves_marker_and_directory(self):
        self.completed();unexpected=self.data/'keep.txt';unexpected.write_text('preserve')
        result=self.run_once()
        self.assertTrue(result['cleaned']);self.assertFalse(result['owned_directory_removed'])
        self.assertTrue(unexpected.exists());self.assertTrue(self.marker.exists())


if __name__=='__main__':unittest.main()
