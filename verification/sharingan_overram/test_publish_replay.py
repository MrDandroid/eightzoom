import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from . import publish as P, replay as R


class PublishReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.work=Path(self.temporary.name)
        self.root=self.work/'generated'
        self.second=self.root/'attempt2'
        self.second.mkdir(parents=True)
        self.destination=self.work/'published'
        self.write(self.root/'execution.json',{'cleanup':{'removed':True}})
        self.write(self.second/'execution.json',{'cleanup':{'removed':False}})
        self.write(self.second/'postrun-cleanup.json',{'cleaned':True,'explicit_cleanup_result':{'removed':True}})
        self.source=self.work/'frozen-source.py';self.source.write_text('# inert archived source\n')
        self.binary=self.work/'tool.exe';self.binary.write_bytes(b'not included binary')
        hashes={str(path):P.digest(path) for path in (self.source,self.binary)}
        for root in (self.root,self.second):self.write(root/'frozen.json',{'hashes':hashes})
        # More than two chunks: both pack and unpack must stream correctly.
        self.payload=bytes(range(256))*769
        (self.second/'pages.order.u32le').write_bytes(self.payload)
        self.write(self.second/'full-trace.summary.json',{'stages':[{
            'bitmap_path':'E:\\old\\pages.bitmap',
            'ordered_pages_u32le_path':'C:\\old\\pages.order.u32le'}]})
        (self.root/'first-attempt.log').write_text('failed attempt retained\n')
        (self.root/'target').mkdir();(self.root/'target/hidden.json').write_text('excluded')
        (self.root/'dense.plcp').write_bytes(b'excluded fixture')
        (self.root/'controller.lock').write_bytes(b'excluded lock')

    def tearDown(self):self.temporary.cleanup()

    def write(self,path,value):path.write_text(json.dumps(value),encoding='utf-8')

    def manifest(self):return json.loads((self.destination/'artifact-manifest.json').read_text())

    def pack(self):return P.publish(self.root,self.destination,self.work)

    def unpack(self,**kwargs):
        with tempfile.TemporaryDirectory() as temp:return R.unpack(self.destination,temp,**kwargs)

    def test_streaming_roundtrip_both_attempts_exclusions_and_portable_replay(self):
        original=(self.second/'pages.order.u32le').read_bytes();self.pack()
        manifest=self.manifest();names=[row['raw_path'] for row in manifest['entries']]
        self.assertIn('base/first-attempt.log',names)
        self.assertIn('attempt2/pages.order.u32le',names)
        self.assertFalse(any('hidden.json' in name or name.endswith(('.exe','.plcp','.lock')) for name in names))
        self.assertEqual((self.second/'pages.order.u32le').read_bytes(),original)
        # Remove original frozen sources: portable replay must use snapshots only.
        self.source.unlink();self.binary.unlink()
        def analyzer(root):
            self.assertTrue((root/'execution.json').is_file())
            self.assertTrue((root.parent/'base/execution.json').is_file())
            self.assertEqual((root/'pages.order.u32le').read_bytes(),self.payload)
            stage=json.loads((root/'full-trace.summary.json').read_text())['stages'][0]
            self.assertEqual(stage['bitmap_path'],'pages.bitmap')
            self.assertEqual(stage['ordered_pages_u32le_path'],'pages.order.u32le')
            return {'engineering_workload_verdict':'PASS','download_gate_verdict':'INCONCLUSIVE'}
        replayed=R.replay(self.destination,analyzer=analyzer)
        self.assertEqual(replayed['frozen_source_snapshots_verified'],2)
        self.assertEqual(replayed['binaries_excluded'],2)
        self.assertFalse(replayed['original_source_paths_accessed'])

    def test_active_or_unclean_experiment_refused_before_destination_write(self):
        (self.second/'execution.json').unlink()
        with self.assertRaises(RuntimeError):self.pack()
        self.assertFalse(self.destination.exists())
        self.write(self.second/'execution.json',{})
        self.write(self.second/'postrun-cleanup.json',{'cleaned':False})
        with self.assertRaises(RuntimeError):self.pack()
        self.assertFalse(self.destination.exists())

    def test_frozen_mismatch_and_existing_publication_never_overwritten(self):
        self.source.write_text('changed')
        with self.assertRaises(ValueError):self.pack()
        self.assertFalse(self.destination.exists())
        self.destination.mkdir();sentinel=self.destination/'keep';sentinel.write_text('preserve')
        with self.assertRaises(RuntimeError):self.pack()
        self.assertEqual(sentinel.read_text(),'preserve')

    def test_corrupt_compressed_and_raw_digests_detected(self):
        self.pack();manifest=self.manifest();entry=manifest['entries'][0]
        zipped=self.destination/entry['gzip_path'];original=zipped.read_bytes()
        zipped.write_bytes(bytes([original[0]^1])+original[1:])
        with self.assertRaises(ValueError):self.unpack()
        zipped.write_bytes(original)
        entry['source_sha256']='0'*64
        self.write(self.destination/'artifact-manifest.json',manifest)
        with self.assertRaises(ValueError):self.unpack()

    def test_escape_absolute_windows_and_duplicate_paths_rejected(self):
        self.pack();original=self.manifest()
        for bad in ('../escape','/absolute','C:/escape','a\\escape','.','a/../escape'):
            manifest=json.loads(json.dumps(original));manifest['entries'][0]['raw_path']=bad
            manifest['entries'][0]['gzip_path']='raw/'+bad+'.gz'
            self.write(self.destination/'artifact-manifest.json',manifest)
            with self.assertRaises(ValueError):self.unpack()
        original['entries'].append(original['entries'][0])
        self.write(self.destination/'artifact-manifest.json',original)
        with self.assertRaises(ValueError):self.unpack()

    def test_raw_total_and_decompression_caps_enforced(self):
        self.pack()
        with self.assertRaises(ValueError):self.unpack(max_bytes=1)
        manifest=self.manifest()
        entry=next(e for e in manifest['entries'] if e['raw_path'].endswith('.u32le'))
        entry['source_bytes']-=1;manifest['total_raw_bytes']-=1
        self.write(self.destination/'artifact-manifest.json',manifest)
        with self.assertRaises(ValueError):self.unpack()

    def test_frozen_snapshot_check_cannot_be_silently_omitted(self):
        self.pack();manifest=self.manifest();manifest['frozen_artifacts']=[]
        self.write(self.destination/'artifact-manifest.json',manifest)
        with self.assertRaises(ValueError):self.unpack()

    def test_source_mtime_change_is_rejected(self):
        path=self.root/'first-attempt.log';actual=path.stat();calls=[]
        original=Path.stat
        def stat(candidate,*args,**kwargs):
            if candidate==path:
                calls.append(1)
                return SimpleNamespace(st_size=actual.st_size,st_ino=actual.st_ino,
                                       st_mtime_ns=actual.st_mtime_ns+len(calls)-1)
            return original(candidate,*args,**kwargs)
        with patch.object(Path,'stat',stat):
            with self.assertRaises(ValueError):
                P.pack_file(path,self.work/'changed.gz','base/first-attempt.log')


if __name__=='__main__':unittest.main()
