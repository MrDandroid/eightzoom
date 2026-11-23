"""Isolated Windows Release HTTP/restart/replay check; never uses the user's store.
python scripts/verify-practice-quality.py --exe ./pluribus-practice-quality-v1.exe --output C:/.../new-evidence
"""
import argparse
import json
import pathlib
import subprocess
import time
import urllib.error
import urllib.request
import uuid

p = argparse.ArgumentParser()
p.add_argument('--exe', required=True)
p.add_argument('--output', required=True)
p.add_argument('--port', type=int, default=18866)
p.add_argument('--hands', type=int, default=24)
p.add_argument('--serve-only', action='store_true', help='Keep the isolated server running for browser QA; Ctrl+C closes it.')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
output = pathlib.Path(a.output).resolve()
output.mkdir(parents=True, exist_ok=False)
exe = pathlib.Path(a.exe).resolve()
base = f'http://127.0.0.1:{a.port}'
process = None
log = (output / 'server.log').open('ab')
latencies = []

def request(route, body=None, status=200):
    raw = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + route, data=raw, headers={'Content-Type':'application/json'} if raw else {})
    started = time.perf_counter()
    try:
        response = urllib.request.urlopen(r, timeout=20)
    except urllib.error.HTTPError as e:
        response = e
    with response:
        assert response.status == status, (route, response.status, response.read())
        result = json.load(response)
    if body is not None:
        latencies.append((time.perf_counter() - started) * 1000)
    return result

def start():
    global process
    process = subprocess.Popen([str(exe),'zoom8-fit','--anchor','zoom8-mix-trained.nrm','web','--assets','web/dist','--port',str(a.port),'--store',str(output/'store'),'--quality-config','configs/practice-quality-v1.json'], cwd=root, stdout=log, stderr=log, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited {process.returncode}; inspect server.log')
        try:
            return request('/api/state')
        except urllib.error.URLError:
            time.sleep(0.1)
    raise TimeoutError('server startup exceeded 30s')

def stop():
    if process and process.poll() is None:
        process.kill()
        process.wait(10)

def post(state, action=None, **extra):
    payload = {'hand_id':state['hand_id'],'revision':state['revision'],'request_id':str(uuid.uuid4()), **extra}
    if action:
        payload['action'] = action
    return request('/api/action' if action else '/api/step', payload), payload

def core(state):
    return {k:v for k,v in state.items() if k != 'persistence'}

def private(state):
    if not state['hand_over']:
        assert all(s['seat'] == 0 or not s.get('cards') for s in state['seats']), 'live hidden cards disclosed'
        assert len(state['board']) in (0,3,4,5)
    for key in ('seed','deck','replays','checkpoint','actor_cards','private_decisions'):
        assert key not in state, f'private field {key} disclosed'

try:
    state = start()
    if a.serve_only:
        print(json.dumps({'browser_test_url':base,'isolated_store':str(output/'store')}), flush=True)
        while process.poll() is None:
            time.sleep(1)
        raise SystemExit(process.returncode)
    assert state['persistence']['durable'] and state['config']['policy'] == 'teacher'
    # Act once and verify at-most-once both now and after forcibly terminating.
    if state['to_act'] == 0:
        state, payload = post(state, 'check_call')
        endpoint = '/api/action'
    else:
        state, payload = post(state)
        endpoint = '/api/step'
    duplicate = request(endpoint, payload)
    assert state == duplicate, 'duplicate request changed its ACK'
    stop()
    recovered = start()
    assert recovered['persistence']['recovered']
    assert core(state) == core(recovered), 'active hand or diagnostics changed after restart'
    assert duplicate == request(endpoint, payload), 'duplicate ACK changed after restart'
    state = recovered
    before = core(state)
    request('/api/action', {'hand_id':0,'revision':0,'action':'check_call','request_id':str(uuid.uuid4())}, 409)
    assert core(request('/api/state')) == before, 'stale request mutated the hand'
    terminals = []
    for hand_index in range(a.hands):
        steps = 0
        while not state['hand_over']:
            private(state)
            if state['to_act'] == 0:
                if hand_index % 5 == 0 and state['legal']['can_fold']:
                    state, _ = post(state, 'fold')
                elif hand_index % 3 == 0 and state['legal']['min_raise_to_ticks']:
                    state, _ = post(state, 'raise_to', amount_ticks=state['legal']['min_raise_to_ticks'])
                else:
                    state, _ = post(state, 'check_call')
            else:
                state, _ = post(state)
            steps += 1
            assert steps < 500
        assert sum(state['result']['net_ticks']) == -state['result']['rake_ticks']
        assert state['accounting']['verified'] is True
        record = state['history'][-1]
        assert record['hand_id'] == state['hand_id']
        replay = request(f"/api/replay?hand_id={state['hand_id']}&session_id={record['session_id']}")
        assert replay['verified'] is True and replay['frames']
        last_board = 0
        for frame in replay['frames']:
            private(frame)
            assert len(frame['board']) >= last_board
            last_board = len(frame['board'])
        terminals.append(record)
        state, _ = post(state, 'next')
    history = request('/api/history?offset=0&limit=500')
    assert history['total'] == a.hands and len(history['records']) == a.hands
    export = request('/api/export')
    assert len(export['records']) == a.hands and all(r['frames'] for r in export['records'])
    before = core(state)
    stop(); state = start()
    assert core(state) == before and len(request('/api/history')) == a.hands
    # Explicit session change archives its active prefix as incomplete, with no fake payoff.
    state = request('/api/session', {'pool':'mixed','stack_mode':'mixed','policy':'candidate','seed':0x829231,'request_id':str(uuid.uuid4())})
    assert state['config']['policy'] == 'candidate'
    for _ in range(12):
        while not state['hand_over'] and state['to_act'] != 0:
            state, _ = post(state)
        if not state['hand_over']:
            break
        state, _ = post(state, 'next')
    private(state)
    diagnostics = state.get('diagnostics')
    assert diagnostics, 'candidate decision diagnostics missing from visible Hero turn'
    assert diagnostics['elapsed_us'] <= 3_000_000
    (output/'candidate-decision.json').write_text(json.dumps(diagnostics,ensure_ascii=False),encoding='utf-8')
    abandoned = [r for r in request('/api/history') if r.get('completion_status') == 'abandoned_on_session_reset']
    assert abandoned and abandoned[-1]['hero_net_ticks'] is None
    prefix = request(f"/api/replay?hand_id={abandoned[-1]['hand_id']}&session_id={abandoned[-1]['session_id']}")
    assert prefix['verified'], 'abandoned active prefix failed replay validation'
    summary = {'passed':True,'completed_hands':a.hands,'replayed_hands':a.hands,'restart_checks':2,'duplicate_checks':2,'illegal_actions':0,'conservation_errors':0,'requests':len(latencies),'mutation_latency_ms':{'p50':sorted(latencies)[len(latencies)//2],'p95':sorted(latencies)[int(len(latencies)*.95)],'p99':sorted(latencies)[min(len(latencies)-1,int(len(latencies)*.99))],'max':max(latencies)},'wal_bytes':(output/'store/practice.wal').stat().st_size,'candidate_diagnostics_present':bool(diagnostics)}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))
finally:
    stop()
    log.close()
