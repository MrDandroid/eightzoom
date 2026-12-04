import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from . import fixed_campaign as desktop
from . import mixed_run


class FormalCampaignTests(unittest.TestCase):
    def setUp(self):
        from . import formal_campaign
        self.formal = formal_campaign
        temporary = tempfile.TemporaryDirectory(dir=desktop.GENERATED)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / 'formal'

    def test_fresh_candidate_has_own_profile_and_accepts_odd_finite_horizons(self):
        job = self.formal.Campaign(self.folder, 23_041, (11,), .1)
        self.assertEqual(mixed_run.PROFILES[job.profile_name], 'zoom8-mixed-depth-v6')
        self.assertEqual(self.formal.DEFAULT_ROOT.name, 'zoom8-mixed-v6-desktop')
        self.assertEqual(job._targets(), (23_041,))
        self.assertEqual(job.status()['iteration'], 0)
        self.assertFalse(self.folder.exists())

    def test_existing_export_must_belong_to_the_same_supplement(self):
        job = self.formal.Campaign(self.folder, 23_041, (11,), .1)
        checkpoint = self.folder / "checkpoint-10000"
        final = self.folder / "exports" / "10000"
        checkpoint.mkdir(parents=True)
        final.mkdir(parents=True)
        policy = final / "policy.bin"
        policy.write_bytes(b"export")
        marker = dict(seed=11, checkpoint_sha256="a"*64, preflop_fill_sha256="b"*64,
                      mixed_depth={"preflop_fill": "sampled-empty-only-v1"})
        (checkpoint / "complete.json").write_text(json.dumps(marker))
        side = dict(rules=self.formal.PROFILE, iteration=10000, mode="average_or_uniform",
                    seed=11, checkpoint_sha256="a"*64, policy_sha256=desktop._sha(policy))
        meta = final / "policy.bin.export.json"
        for missing_or_stale in ({}, {"preflop_fill_sha256": "c"*64}):
            meta.write_text(json.dumps(side | missing_or_stale))
            with self.assertRaises(ValueError):
                job._export(self.folder, checkpoint, 10000)
        meta.write_text(json.dumps(side | {"preflop_fill_sha256": "b"*64}))
        job._export(self.folder, checkpoint, 10000)

    def test_gui_shows_open_sizes_and_waits_for_explicit_budget(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.addCleanup(root.update_idletasks)
        with patch.object(self.formal.Campaign, 'launch') as run:
            panel = self.formal.FormalPane(root, self.folder)
            self.addCleanup(panel.destroy)
            self.assertIn('V6', panel.title_label.cget('text'))
            self.assertIn('总迭代数', panel.target_text.get())
            self.assertIn('最小加到 4BB', panel.menu_label.cget('text'))
            self.assertIn('跟注后底池的 50%、75%、100%、150%', panel.menu_label.cget('text'))
            self.assertIn('120%', panel.menu_label.cget('text'))
            labels = []
            widgets = [panel]
            while widgets:
                widget = widgets.pop()
                widgets.extend(widget.winfo_children())
                if widget.winfo_class() in ('TLabel', 'Label'):
                    labels.append(str(widget.cget('text')))
            self.assertNotIn('10BB', ''.join(labels).replace(' ', ''))
            self.assertEqual(sum('翻前结束免抽水。发出翻牌后抽 5%，整手最多 5BB（10 筹码）' in text for text in labels), 1)
            self.assertNotIn('抽水', panel.menu_label.cget('text'))
            self.assertIn('6 小时', panel.schedule_text.get())
            self.assertFalse(panel.horizon.get())
            panel.start_button.invoke()
            run.assert_not_called()
            panel.horizon.set('23041')
            self.assertIn('1,600', panel.schedule_text.get())
            self.assertIn('400', panel.schedule_text.get())
            panel.threads.set('1')
            panel.start_button.invoke()
            run.assert_called_once_with(threads=1)

    def test_reopening_keeps_same_horizon_and_store(self):
        self.folder.mkdir()
        record = dict(state='stopped', planned=23_041, seeds=[11], store_gb=.2,
                      seed=11, completed_seeds=0, threads=1, message='')
        (self.folder/'controller.json').write_text(json.dumps(record))
        session = self.formal.Session(self.folder)
        self.assertEqual(session.status()['planned'], 23_041)
        with self.assertRaisesRegex(ValueError, '总迭代'):
            session.configure('25000', 1)
        self.assertEqual(session.configure('23041', 1).store, .2)

    def test_wrong_profile_cannot_resume(self):
        marker = self.folder/'seed-11/checkpoints/checkpoint-30'
        marker.mkdir(parents=True)
        for profile in ('v3', 'v4', 'v5'):
            with self.subTest(profile=profile):
                (marker/'complete.json').write_text(json.dumps(dict(iteration=30, rules=mixed_run.PROFILES[profile])))
                with self.assertRaisesRegex(ValueError, '存档'):
                    self.formal.Campaign(self.folder, 23_041, (11,), .1).status()

    def test_separate_windows_cannot_launch_a_second_run_while_one_is_active(self):
        old = self.folder/'run-1'
        old.mkdir(parents=True)
        (old/'controller.json').write_text(json.dumps(dict(state='training', planned=24001, seeds=[11],
            store_gb=.2, seed=11, completed_seeds=0, threads=1, message='')))
        other = self.formal.Session(self.folder/'run-2', self.folder)
        other.job = self.formal.Campaign(other.root, 24001, (11,), .2)
        with patch.object(self.formal.Campaign, 'launch') as launch, \
                patch.object(self.formal.Campaign, 'status', return_value={'active':True}):
            with self.assertRaisesRegex(ValueError, 'run-1'):
                other.launch(1)
            launch.assert_not_called()

    def test_formal_release_uses_its_own_entry_points_and_no_v3_weights(self):
        from . import package_mixed_desktop as packer
        self.assertEqual(packer.FORMAL_PROFILE, self.formal.PROFILE)
        apps = dict(packer.application_files(formal=True))
        self.assertEqual(apps[Path('Start-Training.cmd')].name, 'Start-Formal-Training.cmd')
        self.assertTrue(apps[Path('Start-Formal-Training.cmd')].is_file())
        self.assertIn(Path('verification/zoom8_selfplay/formal_campaign.py'), apps)
        self.assertNotIn(Path('verification/zoom8_selfplay/mixed_campaign.py'), apps)

    def test_gui_can_reopen_completed_run_and_create_separate_new_run(self):
        old = self.folder/'run-1'
        old.mkdir(parents=True)
        state = dict(state='complete', planned=23041, seeds=[11], store_gb=.1,
                     seed=11, completed_seeds=1, threads=1, message='')
        (old/'controller.json').write_text(json.dumps(state))
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.addCleanup(root.update_idletasks)
        pane = self.formal.FormalPane(root, self.folder)
        self.addCleanup(pane.destroy)
        self.assertEqual(pane.campaign.root, old)
        self.assertEqual(pane.horizon.get(), '23041')
        pane.new_button.invoke()
        self.assertEqual(pane.campaign.root, self.folder/'run-2')
        self.assertEqual(pane.horizon.get(), '')
        self.assertFalse((self.folder/'run-2').exists())
        pane.choose_run('run-1')
        self.assertEqual(pane.last_status['state'], 'complete')
        self.assertEqual(json.loads((old/'controller.json').read_bytes()), state)
