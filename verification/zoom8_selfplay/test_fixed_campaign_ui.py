import tkinter as tk
import unittest
from unittest.mock import Mock, patch

from .fixed_campaign_ui import TrainingConsole
from .resource_estimator import BUCKETS, Config


class FixedConsoleTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.addCleanup(self.root.update_idletasks)
        self.backend = Mock()
        self.data = dict(state='idle', active=False, seed=11, planned=100_000_000,
                         iteration=0, saved_iteration=0, completed_seeds=0, threads=0,
                         disk_bytes=0, disk_free_bytes=100*2**30)
        self.backend.status.side_effect = lambda: dict(self.data)
        self.legacy = patch('verification.zoom8_selfplay.live_training.active_run', return_value=None).start()
        self.addCleanup(patch.stopall)

    def console(self):
        return TrainingConsole(self.root, Config(), BUCKETS, campaign=self.backend)

    def test_opens_on_fixed_without_implicitly_starting_or_creating_legacy(self):
        with patch('verification.zoom8_selfplay.resource_estimator_ui.EstimatorWindow') as old:
            app = self.console()
            self.root.update()
            self.assertEqual(app.pages.select(),str(app.fixed))
            old.assert_not_called()
            self.backend.launch.assert_not_called()
            app.fixed.start_button.invoke()
            self.backend.launch.assert_called_once_with(threads=0)
            self.backend.request_stop.assert_not_called()

    def test_active_and_saving_show_real_checkpoint_and_disable_duplicate_clicks(self):
        self.data.update(state='training',active=True,seed=22,completed_seeds=1,
                         iteration=25_250_000,saved_iteration=25_000_000,threads=5,
                         speed=1089.2,disk_bytes=3*2**30)
        app = self.console()
        pane = app.fixed
        self.assertAlmostEqual(float(pane.progress['value']),25.25,places=3)
        self.assertIn('25,000,000',pane.saved_text.get())
        self.assertIn('22',pane.seed_text.get())
        self.assertIn('1 / 3',pane.seed_text.get())
        pane.start_button.invoke()
        self.backend.launch.assert_not_called()
        self.data.update(state='saving')
        pane.stop_button.invoke()
        self.backend.request_stop.assert_called_once()
        pane.refresh()
        pane.stop_button.invoke()
        self.backend.request_stop.assert_called_once()

    def test_completed_does_not_restart_and_stopped_reuses_same_campaign(self):
        self.data.update(state='complete',completed_seeds=3,iteration=100_000_000,
                         saved_iteration=100_000_000,seed=33)
        pane = self.console().fixed
        pane.start_button.invoke()
        self.backend.launch.assert_not_called()
        self.data.update(state='stopped',completed_seeds=0,iteration=1250,saved_iteration=1200,seed=11)
        pane.refresh()
        self.assertIn('继续',pane.start_button.cget('text'))
        pane.threads.set('5')
        pane.start_button.invoke()
        self.backend.launch.assert_called_once_with(threads=5)

    def test_explicit_legacy_page_preserves_old_console_and_blocks_concurrent_start(self):
        with patch('verification.zoom8_selfplay.resource_estimator_ui.EstimatorWindow') as legacy_ui:
            app = self.console()
            app.pages.select(app.legacy_tab)
            self.root.update()
            legacy_ui.assert_called_once()
            legacy = legacy_ui.return_value
            self.data.update(state='training',active=True)
            self.assertFalse(app.legacy_start_allowed())
            legacy.start_training.assert_not_called()
            self.data.update(state='stopped',active=False)
            self.assertTrue(app.legacy_start_allowed())

    def test_restores_legacy_monitor_if_it_is_the_only_active_job(self):
        self.legacy.return_value = 'existing legacy job'
        with patch('verification.zoom8_selfplay.resource_estimator_ui.EstimatorWindow') as legacy_ui:
            app = self.console()
            self.root.update()
            self.assertEqual(app.pages.select(),str(app.legacy_tab))
            legacy_ui.assert_called_once()
            self.backend.launch.assert_not_called()

    def test_real_legacy_button_cannot_start_over_active_fixed_campaign(self):
        self.data.update(state='training',active=True)
        app = self.console()
        with patch('verification.zoom8_selfplay.resource_estimator_ui.EstimatorWindow.calculate'), \
             patch('verification.zoom8_selfplay.resource_estimator_ui.EstimatorWindow._attach_latest'), \
             patch('verification.zoom8_selfplay.live_training.start_background') as old_launch:
            app.pages.select(app.legacy_tab)
            self.root.update()
            app.legacy.start_button.invoke()
            old_launch.assert_not_called()
            self.assertIn('先',app.legacy.status.get())

    def test_status_failure_never_makes_running_task_look_idle_or_allows_start(self):
        pane = self.console().fixed
        self.backend.status.side_effect = OSError('无法读取任务状态')
        pane.refresh()
        pane.start_button.invoke()
        self.backend.launch.assert_not_called()
        self.assertIn('无法读取',pane.state_text.get())


if __name__=='__main__':
    unittest.main()
