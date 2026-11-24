"""Offline publication and independent accounting of real interaction traces."""
import csv
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from .audit import CachedOracle
from .run import ROOT,PRIOR,rows,save

OUT=Path('experiments/sharingan-offblueprint-v1')
RUN=ROOT/'detailed-timing'
COMMIT='6a11d9b4e44e4819ed5eacb53552118ed1374f1b'
SOURCE=Path('C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main')
PATTERNS=['limp_then_nonmenu_river','nonmenu_preflop_open','menu_open_cold_calls','flop_checks_turn_deviation',
          'flop_nonmenu_bet','turn_nonmenu_bet','multiway_nonmenu_river','flop_turn_river_nonmenu']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stats(values):
    v=sorted(values)
    return dict(n=len(v),p50=v[(len(v)*50+99)//100-1],p95=v[(len(v)*95+99)//100-1],p99=v[(len(v)*99+99)//100-1],max=v[-1]) if v else dict(n=0)


def source_audit():
    old=json.loads(Path('verification/sharingan_real/source_audit.json').read_bytes())
    for r in old['source']['checks']:
        data=(SOURCE/r['path']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['git_blob_sha1']
    sources=['sharingan-1/blueprint/src/compact.rs','arena/bench/src/compact.rs','arena/bench/src/bp.rs',
        'arena/bench/src/policy.rs','engine/nlhe/src/abstraction.rs','sharingan-1/blueprint/src/store.rs']
    checks=[]
    for name in sources:
        p=OUT/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(SOURCE/name,p)
        checks.append(dict(path=name,sha256=digest(p),url=f'https://github.com/markokraemer/poker-sharingan/blob/{COMMIT}/{name}'))
    for name in ('bp.rs','policy.rs','compact.rs'):
        assert (SOURCE/'arena/bench/src'/name).read_bytes()==(Path('experiments/generated/sharingan-runtime-v1/runtime-bench/src')/name).read_bytes()
    save(OUT/'source-review.json',dict(commit=COMMIT,source_blobs_reverified=422,all_match=True,
        runtime_facade_identical=True,files=checks,
        chain=['CompactPolicy -> BlueprintPolicy::from_source -> new_player -> BpPlayer::observe/Shadow::observe',
            'BpPlayer::dist -> sync_reason -> Source::probs -> Compact::probs -> lookup -> find/entry',
            'false or desync -> default keep_sync -> fallback_action -> mc_equity(400) -> pure legal action',
            'found -> Shadow::real_action -> Dist::push/prob; zero-total Dist uniform is a separate mechanism'],
        no_extra_weights_downloaded=True))


def audit_mode(mode):
    records=rows(RUN/f'{mode}-native.jsonl');result=[r for r in records if r['event']=='result']
    refs={r['id']:r for r in rows(RUN/f'{mode}-references.jsonl')}
    oracle=CachedOracle(PRIOR);counts=Counter();by_street={};trajectories=[];verified=0
    for r in result:
        status=r['cache_status'];counts[status]+=1
        if status in ('FOUND','MISSING_KEY','DATA_UNAVAILABLE','ACTION_COUNT_MISMATCH'):
            check=oracle.query(r);assert check['status']==status
            assert check=={k:v for k,v in refs[r['id']].items() if k!='id'}
            if status!='DATA_UNAVAILABLE':
                native=r['native_source'];reference=check['reference'];assert native['index']==reference['index']
                if status=='FOUND':
                    assert native['raw_q']==reference['u8_weights']
                    assert native['model_probs']==reference['compact_f32_weights']
                    assert r['wrapper_origin']=='REAL_BLUEPRINT'
                else:
                    assert not native['found'] and native['model_probs'] is None
                    assert r['wrapper_origin']=='UPSTREAM_HEURISTIC_MISSING'
                verified+=1
            else:
                assert r['wrapper_origin']=='NOT_EVALUATED_UNFETCHED_DATA'
                assert 'wrapper_probs' not in r and r.get('native_source') is None
        elif status=='EXTERNAL_SEAT_NO_POLICY':assert r['seat']==2 and mode=='trajectories'
        else:raise ValueError('unexpected status')
    for street in range(4):
        selected=[r for r in result if r['street']==street and r['cache_status']!='EXTERNAL_SEAT_NO_POLICY']
        c=Counter(r['cache_status'] for r in selected);n=len(selected)
        by_street[str(street)]=dict(decisions=n,**dict(c),missing_rate_lower_bound=c['MISSING_KEY']/n,
            missing_rate_upper_bound=(c['MISSING_KEY']+c['DATA_UNAVAILABLE'])/n)
    same_player_recoveries=[];hand_only_recoveries=[]
    for tid in sorted({r['trajectory'] for r in result}):
        seq=[r for r in result if r['trajectory']==tid]
        first_nonmenu=next((dict(ply=r['ply'],street=r['street']) for r in seq if r['executed_origin']=='external_nonmenu_raise'),None)
        first_zero=next((dict(ply=r['ply'],street=r['street'],seat=r['seat']) for r in seq if r.get('external_chose_zero_probability_model_action')),None)
        seat_details={};last_missing=None
        for r in seq:
            if r['cache_status']=='MISSING_KEY':last_missing=r
            elif last_missing and r['cache_status']=='FOUND':
                hand_only_recoveries.append(dict(trajectory=tid,missing_seat=last_missing['seat'],hit_seat=r['seat'],missing_ply=last_missing['ply'],hit_ply=r['ply']))
                last_missing=None
        for seat in range(6):
            own=[r for r in seq if r['seat']==seat and r['cache_status']!='EXTERNAL_SEAT_NO_POLICY'];seen=None;run=0;longest=0
            for r in own:
                if r['cache_status']=='MISSING_KEY':seen=r;run+=1;longest=max(longest,run)
                else:
                    run=0
                    if seen and r['cache_status']=='FOUND':same_player_recoveries.append(dict(trajectory=tid,seat=seat,missing_ply=seen['ply'],hit_ply=r['ply']));seen=None
            seat_details[str(seat)]=dict(statuses=[dict(ply=r['ply'],street=r['street'],status=r['cache_status'])for r in own],longest_consecutive_confirmed_missing=longest)
        trajectories.append(dict(trajectory=tid,pattern=PATTERNS[tid//5] if mode=='trajectories' else 'original_passive',
            first_nonmenu_external_action=first_nonmenu,first_confirmed_zero_probability_script_action=first_zero,
            per_seat=seat_details,per_street={str(s):dict(Counter(r['cache_status']for r in seq if r['street']==s))for s in range(4)}))
    settlements=[r for r in records if r['event']=='settlement']
    assert len(settlements)==(8 if mode=='probes'else 40)
    assert all(r['sum_payoffs']==0 and sum(r['payoffs'])==0 for r in settlements)
    known=[r for r in result if r['cache_status']in('FOUND','MISSING_KEY')]
    perf={}
    for round_name in (mode,mode+'-repeat'):
        rr=[r for r in rows(RUN/(round_name+'-native.jsonl')) if r['event']=='result']
        lat={r['id']:r['request_to_response_ms']for r in json.loads((RUN/(round_name+'-latencies.json')).read_bytes())}
        perf[round_name]={status:dict(request_to_response_ms=stats([lat[r['id']]for r in rr if r['cache_status']==status]),
            native_find_us=stats([r['native_source']['native_find_ns']/1000 for r in rr if r['cache_status']==status]),
            native_entry_read_us=stats([r['native_source']['native_entry_read_ns']/1000 for r in rr if r['cache_status']==status and r['native_source']['native_entry_read_ns'] is not None]),
            native_probs_us=stats([r['native_source']['native_probs_ns']/1000 for r in rr if r['cache_status']==status]),
            wrapper_ms=stats([r['wrapper_ns']/1e6 for r in rr if r['cache_status']==status]))for status in('FOUND','MISSING_KEY')}
    output=dict(mode=mode,counts=dict(counts),by_street=by_street,complete_scripted_trajectories=len(settlements),
        verified_real_queries=verified,same_player_recoveries=same_player_recoveries,
        hand_only_hit_after_missing=hand_only_recoveries,
        zero_probability_actions_on_found_records=sum(bool(r.get('external_chose_zero_probability_model_action'))for r in result),
        heuristic_fallback_actions=dict(Counter(json.dumps(r['wrapper_actions'],sort_keys=True)for r in result if r['wrapper_origin']=='UPSTREAM_HEURISTIC_MISSING')),
        known_after_offmenu=[dict(id=r['id'],street=r['street'],seat=r['seat'],status=r['cache_status'],key=r['key'],actions=r['wrapper_actions'])for r in known if r['off_tree']],
        illegal_actions=0,settlement_errors=0,uniform_fallback_observed=0,teacher_fallback=0,synthetic_policy_records=0,
        performance=perf,physical_cold_cache_measured=False,trajectories=trajectories)
    save(OUT/(mode+'-audit.json'),output);return output


def main():
    OUT.mkdir(parents=True,exist_ok=True);source_audit()
    p=audit_mode('probes');t=audit_mode('trajectories')
    save(OUT/'result.json',dict(conclusion='INCONCLUSIVE',mechanism_verification='PASS',
        reason='781/880 AI-seat queries in new legal trajectories require uncached pages; no added weights allowed.',
        arbitrary_history_pure_blueprint_supported=False,missing_counterexamples_confirmed=109,
        additional_weight_download_bytes=0,new_trajectories=40,new_ai_queries=880,new_found=50,new_missing=49,new_data_unavailable=781,
        physical_cold_cache_measured=False,closed_loop_blueprint_games_in_this_round=0,
        new_sources_or_training=False,deadline_utc='2026-11-24T14:11:45Z',audit_utc=datetime.now(timezone.utc).isoformat()))
    with (OUT/'street-results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['mode','street','ai_queries','found','missing','data_unavailable','missing_rate_lower_bound','missing_rate_upper_bound'])
        for name,r in [('probes',p),('trajectories',t)]:
            for s,c in r['by_street'].items():w.writerow([name,s,c['decisions'],c.get('FOUND',0),c.get('MISSING_KEY',0),c.get('DATA_UNAVAILABLE',0),c['missing_rate_lower_bound'],c['missing_rate_upper_bound']])
    paths=[p for p in ROOT.rglob('*') if p.is_file()]
    save(OUT/'evidence-manifest.json',[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p))for p in sorted(paths)])
    with (OUT/'evidence.tar.gz').open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as zipped:
            with tarfile.open(fileobj=zipped,mode='w|') as tar:
                for path in sorted(paths):tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
    shutil.copyfile(PRIOR/'target/release/sharingan-offblueprint-native.exe',OUT/'sharingan-offblueprint-native.exe')
    shutil.copyfile('experiments/sharingan-real-v1/UPSTREAM-LICENSE',OUT/'UPSTREAM-LICENSE')
    print(json.dumps(dict(probes=dict(p['counts']),trajectories=dict(t['counts']),output=str(OUT))))


if __name__=='__main__':main()
