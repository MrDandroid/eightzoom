"""Independent fixtures for strict counterfactual data and allocation math."""
import json
import unittest
import numpy as np
from . import regression_attribution as a


FIELDS = ['rank_price_tree', 'categorical_spend_budget', 'synthetic_stochastic_lag']


def fixture():
    expected = dict(version='zoom8-factorial-attribution-v1', seed=11,
                    deck_seed=202611262202, clusters_per_field=2,
                    fields=FIELDS, original_bb_ticks=200,
                    factor_order=list(a.FACTORS),
                    model_manifest_sha256={'early': 'a'*64, 'late': 'b'*64})
    rows = [dict(type='protocol', **expected)]
    for arm in range(8):
        for field in FIELDS:
            for cluster in range(2):
                ticks = [arm*200 + cluster]*8
                rows.append(dict(type='cluster', arm_mask=arm, field=field,
                                 cluster=cluster, returns_ticks=ticks,
                                 returns_original_bb=[v/200 for v in ticks],
                                 rake_ticks=[0]*8, complete_hands=8,
                                 illegal_count=0, conservation_failures=0))
        rows.append(dict(type='summary', arm_mask=arm, complete_hands=48,
                         illegal_count=0, conservation_failures=0,
                         counts=[[[16,16,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]] for _ in range(3)],
                         action_counts=[[[0,16,0],[0,0,0],[0,0,0],[0,0,0]] for _ in range(3)],
                         terminal_engine_street_counts=[[0,0,0,16] for _ in range(3)],
                         last_hero_street_counts=[[16,0,0,0,0] for _ in range(3)],
                         last_hero_street_returns_ticks=[[arm*3200+8,0,0,0,0] for _ in range(3)],
                         support_transitions=[[[[0]*3 for _ in range(3)] for _ in range(4)] for _ in range(3)],
                         uninformed_routing_action_disagreements=[[0]*4 for _ in range(3)]))
        rows[-1].update(counter_order=['decisions','matched','empty_uniform','missing_uniform'],
            action_order=['fold','check_call','raise'],support_order=['matched','empty_uniform','missing_uniform'],
            last_hero_street_order=['preflop','flop','turn','river','no_hero_decision'])
    rows.append(dict(type='model_integrity', unchanged_after_evaluation=True,
                     model_manifest_sha256=expected['model_manifest_sha256']))
    return rows, expected


class AttributionTests(unittest.TestCase):
    def api(self, name):
        self.assertTrue(hasattr(a, name), f'{name} must be implemented')
        return getattr(a, name)

    def test_factor_labels_do_not_claim_all_old_uninformed_changes_are_learning(self):
        self.assertEqual(a.FACTORS,['preflop_late','old_informed_post_late','old_uninformed_post_late'])

    def test_mechanism_summaries_require_valid_counter_accounting(self):
        parse=self.api('parse_factorial')
        for defect in ('negative','shape','terminal','actions','returns','transitions','routing'):
            rows,expected=fixture();summary=next(r for r in rows if r['type']=='summary')
            if defect=='negative': summary['counts']=[-1]
            elif defect=='shape': summary['action_counts']='bad'
            elif defect=='terminal': summary['terminal_engine_street_counts'][0][0]=-1
            elif defect=='actions': summary['action_counts'][0][0][1]+=1
            elif defect=='returns': summary['last_hero_street_returns_ticks'][0][0]+=1
            elif defect=='transitions': summary['support_transitions'][0][1][2][2]=1
            else: summary['uninformed_routing_action_disagreements'][0][1]=1
            with self.subTest(defect=defect),self.assertRaises(ValueError):parse(map(json.dumps,rows),expected)

    def test_additive_and_three_way_interaction_shapley_are_exact(self):
        split = self.api('shapley_components')
        x = np.array([sum(w for i,w in enumerate((1,2,4)) if mask & (1<<i))
                      for mask in range(8)], dtype=np.int64)[:,None,None]
        np.testing.assert_allclose(split(x).ravel(), [1,2,4], atol=1e-12)
        x[:] = 0; x[7] = 6
        np.testing.assert_allclose(split(x).ravel(), [2,2,2], atol=1e-12)
        np.testing.assert_allclose(split(x).sum(axis=0), x[7]-x[0], atol=1e-12)

    def test_all_background_contrasts_expose_interactions(self):
        conditional = self.api('conditional_contrasts')
        x = np.arange(8, dtype=float)
        c = conditional(x)
        self.assertEqual(sorted(c), [0,1,2])
        np.testing.assert_array_equal(c[0], [1]*4)
        np.testing.assert_array_equal(c[1], [2]*4)
        np.testing.assert_array_equal(c[2], [4]*4)
        x[7] += 10
        self.assertEqual(sorted(conditional(x)[0]), [1,1,1,11])

    def test_invalid_factor_math_rejected(self):
        split = self.api('shapley_components')
        for value in (np.zeros((7,2)), np.full((8,2), np.nan)):
            with self.assertRaises(ValueError): split(value)

    def test_strict_parser_accepts_complete_integer_tick_cube(self):
        parse = self.api('parse_factorial')
        rows, expected = fixture()
        cube, summaries = parse(map(json.dumps, rows), expected)
        self.assertEqual(cube.shape, (8,3,2,8))
        self.assertEqual(cube.dtype, np.int64)
        self.assertEqual(len(summaries), 8)
        self.assertEqual(cube[7,2,1,6], 1401)

    def test_parser_rejects_duplicate_missing_wrong_unit_and_protocol(self):
        parse = self.api('parse_factorial')
        for defect in ('duplicate','missing','unit','bool_tick','manifest','summary','illegal'):
            with self.subTest(defect=defect):
                rows, expected = fixture()
                if defect == 'duplicate': rows.insert(2, rows[1].copy())
                elif defect == 'missing': rows.pop(1)
                elif defect == 'unit': rows[1]['returns_original_bb'][0] = 2
                elif defect == 'bool_tick': rows[1]['returns_ticks'][0] = True
                elif defect == 'manifest': rows[0]['model_manifest_sha256'] = {}
                elif defect == 'summary': rows.pop(-2)
                else: rows[1]['illegal_count'] = 1
                with self.assertRaises(ValueError): parse(map(json.dumps, rows), expected)

    def test_endpoint_validation_requires_every_tick(self):
        verify = self.api('validate_endpoints')
        cube = np.arange(8*3*2*8).reshape(8,3,2,8).astype(np.int64)
        early, late = cube[0].copy(), cube[7].copy()
        verify(cube, early, late)
        late[2,1,7] += 1
        with self.assertRaises(ValueError): verify(cube, early, late)

    def test_new_compute_window_needs_explicit_bounded_approval(self):
        check = self.api('authorized_deadline')
        auth = dict(explicit_time_approval=True, approved_epoch=100., deadline=7300.,
                    disk_gib=40, rss_gib=14, no_training=True, api_dollars=0, server_dollars=0)
        self.assertEqual(check(auth, 101.), 7300.)
        for key,value in [('explicit_time_approval',False),('deadline',7301.),
                          ('rss_gib',15),('disk_gib',41),('api_dollars',1),
                          ('no_training',False)]:
            broken=dict(auth);broken[key]=value
            with self.assertRaises(ValueError):check(broken,101.)
        for now in (99.,7300.,float('nan')):
            with self.assertRaises(ValueError):check(auth,now)

    def test_replay_gets_whole_remaining_window_with_return_margin(self):
        budget=self.api('command_budget')
        self.assertEqual(budget(7200), (7185,7170))
        self.assertEqual(budget(900), (885,870))
        for seconds in (30,0,float('nan')):
            with self.assertRaises(ValueError):budget(seconds)

    def test_explicit_no_time_limit_keeps_all_resource_limits(self):
        check=self.api('authorized_deadline')
        auth=dict(explicit_time_approval=True,approved_epoch=100.,deadline=None,no_time_limit=True,
                  disk_gib=40,rss_gib=14,no_training=True,api_dollars=0,server_dollars=0)
        self.assertEqual(check(auth,1000000.),float('inf'))
        self.assertEqual(a.command_budget(float('inf')),(7200,7185))
        for key,value in [('no_time_limit',False),('deadline',7300.),('rss_gib',15),('disk_gib',41)]:
            broken=dict(auth);broken[key]=value
            with self.assertRaises(ValueError):check(broken,101.)
        with self.assertRaises(ValueError):a.command_budget(float('-inf'))

    def test_replication_freezes_new_deck_models_and_only_declared_comparisons(self):
        plan=self.api('study_parameters')
        old=dict(clusters=8192,final_deck_seed=202611262202,model_hashes={'a':'a'*64})
        self.assertEqual(plan(old),(8192,202611262202))
        fresh=dict(kind='preflop-mechanism-replication-v1',clusters=8192,deck_seed=202611270429,
                   comparison_masks=[0,6,7],model_hashes=old['model_hashes'])
        self.assertEqual(plan(old,fresh),(8192,202611270429))
        for k,v in [('deck_seed',old['final_deck_seed']),('comparison_masks',[0,2,7]),
                    ('clusters',1024),('model_hashes',{})]:
            bad=dict(fresh);bad[k]=v
            with self.assertRaises(ValueError):plan(old,bad)

    def test_watchdog_admits_only_known_owned_controller_modules(self):
        from . import growth_watchdog as watch
        self.assertTrue(hasattr(watch,'allowed_campaign'))
        for module in ('verification.zoom8_selfplay.growth1m',
                       'verification.zoom8_selfplay.regression_attribution'):
            self.assertTrue(watch.allowed_campaign(['python','-m',module,'run']))
        self.assertFalse(watch.allowed_campaign(['python','-m','other.project']))

    def test_report_uses_tick_units_and_independent_cluster_axis(self):
        analyze=self.api('analyze_factorial')
        cube=np.zeros((3,8,3,4,8),dtype=np.int64)
        for mask in range(8):
            cube[:,mask]=sum(w for bit,w in enumerate((200,400,800)) if mask&(1<<bit))
        r=analyze(cube)
        self.assertEqual(r['endpoint_delta']['overall']['net_bb100'],700)
        self.assertEqual(r['endpoint_delta']['overall']['independent_deal_clusters'],4)
        for factor,w in zip(a.FACTORS,(100,200,400)):
            self.assertAlmostEqual(r['shapley'][factor]['overall']['net_bb100'],w)

    def test_child_monitor_keeps_explicit_attribution_root(self):
        import contextlib
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        root=Path('E:/eightzoom/outputs/zoom8-growth1m-v1-attribution-custom')
        g=SimpleNamespace(jobs=SimpleNamespace(REPO=Path('E:/eightzoom/worktrees/universal-zoom8'),
            job_environment=lambda:{'ZOOM8_CORRECTED_GROWTH_ROOT':str(root)}))
        with patch.object(Path,'open',side_effect=lambda *x,**k:contextlib.nullcontext(None)),patch('subprocess.Popen') as popen:
            a._child(root,g,'watchdog')
            self.assertEqual(popen.call_args.kwargs['env'].get('ZOOM8_ATTRIBUTION_ROOT'),str(root))


if __name__ == '__main__': unittest.main()
