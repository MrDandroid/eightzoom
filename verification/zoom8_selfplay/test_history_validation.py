import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import history_validation as h


class HistoryValidationTests(unittest.TestCase):
    def test_native_model_config_cannot_overwrite_audit_lineage(self):
        source=h.live.source_manifest()
        with tempfile.TemporaryDirectory(dir=h.live.OUTPUTS/'zoom8-validation-tmp') as tmp:
            root=Path(tmp)
            def native_boundary(out,name,command,budget):
                if name=='import':
                    (out/'config.json').write_bytes(b'native model configuration')
                else:(out/f'{name}-queries.jsonl').write_bytes(b'{}\n')
                h.live.atomic(out/f'{name}.json',{})
                h.live.atomic(out/f'{name}.run.json',{})
            with patch.object(h.live,'OUTPUTS',root),patch.object(h.live,'CONTROL',root/'control'), \
                    patch.object(h.live,'active_run',return_value=None), \
                    patch.object(h.live,'source_manifest',return_value=source), \
                    patch.object(h,'job',side_effect=native_boundary):
                h.bench()
            out=next(root.glob('zoom8-history-validation-*'))
            self.assertEqual(h.live.read(out/'bench-result.json')['status'],'passed')
            self.assertEqual(h.live.read(out/'audit-config.json')['source_manifest_sha256'],h.sha(source))
            self.assertEqual((out/'config.json').read_bytes(),b'native model configuration')
