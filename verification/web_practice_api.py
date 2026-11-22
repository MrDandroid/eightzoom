"""Exercise a disposable live eightzoom web session; use a dedicated server port."""
import argparse
import json
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18767')
    args = parser.parse_args()
    url = args.url.rstrip('/')
    actions = raises = showdowns = refunds = 0

    def request(path, body=None, expected=200):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url+path, data=data, headers={} if data is None else {'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=20) as reply:
                status, result = reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            status, result = error.code, json.load(error)
        assert status == expected, (path, status, result)
        return result

    def reset(seed, pool='mixed', mode='mixed'):
        return request('/api/session', {'seed':seed,'pool':pool,'stack_mode':mode})

    def act(state, action, amount=None, expected=200):
        body = {'hand_id':state['hand_id'],'revision':state['revision'],'action':action}
        if amount is not None:
            body['amount_ticks'] = amount
        return request('/api/action', body, expected)

    def check(state):
        assert len(state['seats']) == 8
        assert len(state['board']) in (0,3,4,5)
        assert len({c for seat in state['seats'] for c in seat.get('cards', [])} | set(state['board'])) == sum(len(seat.get('cards', [])) for seat in state['seats']) + len(state['board'])
        if not state['hand_over']:
            assert all('cards' not in seat for seat in state['seats'] if seat['seat'] != 0)
        else:
            assert sum(state['result']['net_ticks']) == -state['result']['rake_ticks']
            assert state['seats'][0]['stack_ticks'] == 20000 + state['result']['hero_net_ticks']
            assert all('cards' not in seat for seat in state['seats'] if seat['seat'] != 0 and seat['status'] == 'folded')

    state = reset(871)
    for _ in range(24):
        check(state)
        before = state
        state = act(state, 'fast_fold')
        assert state['hand_id'] != before['hand_id']
        assert state['stats']['hands'] == before['stats']['hands'] + 1
        record = state['history'][-1]
        contributions = [0]*8
        for event in record['events']:
            contributions[event['seat']] += event['amount_ticks']
        refund = max(0, contributions[0] - max(contributions[1:]))
        assert record['hero_net_ticks'] == -contributions[0]+refund
        act(before, 'fast_fold', expected=409)
        assert request('/api/state') == state

    state = reset(9987)
    for _ in range(20):
        while not state['hand_over']:
            check(state)
            if state['to_act'] == 0:
                maximum = state['legal']['max_raise_to_ticks']
                if maximum is not None:
                    act(state, 'raise_to', maximum+1, expected=409)
                    assert request('/api/state') == state
                minimum = state['legal']['min_raise_to_ticks']
                if minimum is not None and raises < 4:
                    state = act(state, 'raise_to', minimum)
                    raises += 1
                else:
                    state = act(state, 'check_call')
            else:
                state = request('/api/step', {'hand_id':state['hand_id'],'revision':state['revision']})
            actions += 1
        check(state)
        showdowns += int(len(state['board']) == 5)
        assert state['stats']['net_ticks'] == sum(h['hero_net_ticks'] for h in state['history'])
        state = act(state, 'next')

    for seed in range(20):
        state = reset(seed, 'tight')
        while state['to_act'] != 0 and not state['hand_over']:
            state = request('/api/step', {'hand_id':state['hand_id'],'revision':state['revision']})
        if state['hand_over']:
            continue
        low, high = state['legal']['min_raise_to_ticks'], state['legal']['max_raise_to_ticks']
        if low is None or not low <= 19000 <= high:
            continue
        state = act(state, 'raise_to', 19000)
        if state['hand_over']:
            continue
        state = act(state, 'fast_fold')
        record = state['history'][-1]
        commitments = [0]*8
        for event in record['events']:
            commitments[event['seat']] += event['amount_ticks']
        refund = max(0, commitments[0]-max(commitments[1:]))
        assert record['hero_net_ticks'] == -commitments[0]+refund
        refunds += int(refund > 0)

    def seeded_episode():
        state = reset(44291, mode='100')
        records = []
        for _ in range(2):
            while not state['hand_over']:
                state = act(state, 'check_call') if state['to_act'] == 0 else request('/api/step', {'hand_id':state['hand_id'],'revision':state['revision']})
            record = state['history'][-1]
            records.append({key:record[key] for key in ['hero_cards','board','hero_net_ticks','rake_ticks','events']})
            state = act(state, 'next')
        return records
    assert seeded_episode() == seeded_episode()
    print(json.dumps({'status':'PASS','initial_fast_folds':24,'paced_hands':20,'paced_actions':actions,'raises':raises,'showdowns':showdowns,'raise_then_fastfold_refund_cases':refunds,'two_hand_seeded_reproduction':True},indent=2))


if __name__ == '__main__':
    main()
