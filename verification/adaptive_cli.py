"""Exercise the Windows release public-state adapter and bounded local play."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    exe, config = (Path(value).resolve() for value in sys.argv[1:3])
    prefix = [str(exe), 'zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast', 'adaptive']

    def run(*args, ok=True):
        result = subprocess.run([*prefix, *map(str, args)], capture_output=True, encoding='utf-8', timeout=60)
        assert (result.returncode == 0) == ok, (args, result.returncode, result.stdout, result.stderr)
        return result.stdout

    with TemporaryDirectory(prefix='adaptive-v1-cli-') as tmp:
        directory = Path(tmp)
        state = directory / 'public.json'
        spot = {'button': 0, 'hero': 0, 'stacks_ticks': [10000, 15001, 20000, 30000, 40000, 50000, 59900, 60000],
                'hero_cards': 'As Kd', 'board': '', 'key': 503119,
                'actions': [{'seat': 4, 'kind': 'raise', 'raise_to_ticks': 800},
                            {'seat': 5, 'kind': 'call'}, {'seat': 6, 'kind': 'raise', 'raise_to_ticks': 2000},
                            {'seat': 7, 'kind': 'fold'}]}

        def put(d):
            state.write_text(json.dumps(d), encoding='utf-8')

        put(spot)
        outputs = []
        for tier in (0, 3):
            result = json.loads(run('--config', config, 'decide', '--state', state, '--tier', tier))
            decision = result['decision']
            assert result['state'] == dict(spot, observations=None, player_ids=None, actions=[
                dict(event, raise_to_ticks=event.get('raise_to_ticks')) for event in spot['actions']])
            if isinstance(decision['action'], dict):
                lo, hi = result['raise_to_min_max_ticks']
                assert lo <= decision['action']['RaiseTo'] <= hi
            assert result['adapter_total_us'] >= decision['elapsed_us'] > 0
            assert len(decision['model_samples']) == 3 and result['student_estimates']['values']
            outputs.append(decision)
        assert outputs[-1]['samples'] > 0
        for invalid in (dict(spot, board='2s 3d 4h'), dict(spot, hero=7),
                        dict(spot, hero_cards='As As'), dict(spot, opponent_cards=['Qc Qd'])):
            put(invalid)
            run('decide', '--state', state, ok=False)
        put(spot)
        short = json.loads(config.read_text(encoding='utf-8'))
        short['budgets_ms'][0] = 1
        sub = directory / 'one-ms.json'
        sub.write_text(json.dumps(short), encoding='utf-8')
        decision = json.loads(run('--config', sub, 'decide', '--state', state, '--tier', 0))['decision']
        assert decision['timed_out'] and decision['reliability'] in ('LOW_CONFIDENCE', 'MODEL_SENSITIVE')
        assert decision['elapsed_us'] <= 10000, decision
        trial = run('--config', config, 'play', '--tier', 0, '--hands', 4, '--seed', 4218)
        assert 'hands=4' in trial
    print('Adaptive CLI passed ordered legal replay, future/hidden-card rejection, bounded timeout and local play.')


if __name__ == '__main__':
    main()
