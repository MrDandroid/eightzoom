import struct,unittest,tempfile
from pathlib import Path
import numpy as np
from .temporal_storage import canonical,guard,GIB,jobs

class StorageChecks(unittest.TestCase):
    def test_record_order_is_not_mistaken_for_changed_values(self):
        root=Path('E:/eightzoom/outputs/zoom8-test-temp');root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            a,b,c=[Path(d)/n for n in ['a.bin','b.bin','c.bin']]
            records=[struct.pack('<QQBB',20,0,2,0),struct.pack('<QQBB',10,2,2,1)]
            arena=np.array([3,7,11,13,17,19],dtype='<i4').tobytes();header=struct.pack('<8sQQ',b'PLBP4\0\0\0',2,6)
            a.write_bytes(header+b''.join(records)+arena);b.write_bytes(header+b''.join(reversed(records))+arena)
            changed=np.array([3,7,11,13,17,20],dtype='<i4').tobytes();c.write_bytes(header+b''.join(records)+changed)
            self.assertEqual(canonical(a),canonical(b));self.assertNotEqual(canonical(a),canonical(c))
    def test_step1_keeps_deadline_and_8gib_artifact_guard(self):
        ok=dict(now=jobs.DEADLINE-1,rss=GIB,available=8*GIB,free=100*GIB,added=8*GIB)
        self.assertIsNone(guard(**ok))
        self.assertIsNotNone(guard(**(ok|{'added':8*GIB+1})))
        self.assertIsNotNone(guard(**(ok|{'now':jobs.DEADLINE})))

if __name__=='__main__':unittest.main()
