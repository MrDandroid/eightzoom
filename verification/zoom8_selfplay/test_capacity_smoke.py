import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import capacity_smoke as smoke


class CapacitySmokeTests(unittest.TestCase):
    def test_readonly_comparison_excludes_training_allocation(self):
        with tempfile.TemporaryDirectory(dir=smoke.live.OUTPUTS/'zoom8-validation-tmp') as tmp:
            control = Path(tmp)/'control'
            control.mkdir()
            def check_owned_lock(*args):
                with self.assertRaises(OSError):
                    with smoke.live.controller_lock():
                        self.fail('A second controller acquired the Store allocation lock')
            with patch.object(smoke.live,'CONTROL',control), \
                    patch.object(smoke,'guarded_reindex',side_effect=check_owned_lock):
                smoke.isolated_reindex(Path(tmp),{}, {},20*1024**3)
