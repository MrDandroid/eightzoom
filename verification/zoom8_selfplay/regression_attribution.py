"""Frozen-policy counterfactual attribution; never trains or exports models."""
import json
import math
import numpy as np

FIELDS = ['rank_price_tree', 'categorical_spend_budget', 'synthetic_stochastic_lag']
FACTORS = ['preflop_late', 'old_informed_post_late', 'old_uninformed_post_late']


def authorized_deadline(auth, now):
    if (not isinstance(auth,dict) or auth.get('explicit_time_approval') is not True
            or auth.get('no_training') is not True
            or any(auth.get(k) != v for k,v in dict(disk_gib=40,rss_gib=14,api_dollars=0,server_dollars=0).items())):
        raise ValueError('explicit no-training compute approval required')
    start=auth.get('approved_epoch'); end=auth.get('deadline')
    if (type(start) not in (int,float) or type(now) not in (int,float)
            or not all(math.isfinite(x) for x in (start,now)) or now<start):
        raise ValueError('invalid approval epoch')
    if auth.get('no_time_limit') is True:
        if end is not None:raise ValueError('unlimited approval has a contradictory deadline')
        return math.inf
    if (auth.get('no_time_limit') not in (None,False) or type(end) not in (int,float)
            or not math.isfinite(end) or not now < end or not 0 < end-start <= 7200):
        raise ValueError('authorized diagnostic window missing/expired/over120min')
    return end


def command_budget(remaining):
    # Operational per-process stall guard; an explicitly unlimited campaign
    # has no aggregate deadline and retains every RAM/disk/no-training limit.
    if remaining==math.inf:return 7200,7185
    if not math.isfinite(remaining) or remaining <= 45:
        raise ValueError('insufficient authorized replay return margin')
    parent=min(7200,int(remaining-15))
    return parent,parent-15


def study_parameters(original,replication=None):
    if original.get('clusters')!=8192 or original.get('final_deck_seed')!=202611262202:
        raise ValueError('historical diagnostic deck changed')
    if replication is None:return 8192,202611262202
    if (replication.get('kind')!='preflop-mechanism-replication-v1'
            or replication.get('clusters')!=8192
            or type(replication.get('deck_seed')) is not int
            or replication['deck_seed']==original['final_deck_seed']
            or replication.get('comparison_masks')!=[0,6,7]
            or replication.get('model_hashes')!=original['model_hashes']):
        raise ValueError('replication must freeze a new deck and original model comparisons')
    return replication['clusters'],replication['deck_seed']


def _factor_values(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim < 1 or x.shape[0] != 8 or not np.isfinite(x).all():
        raise ValueError('eight finite factor arms required')
    return x


def conditional_contrasts(values):
    """All four backgrounds for each factor; no claim of one unique cause."""
    x = _factor_values(values)
    return {i: np.stack([x[m | (1 << i)] - x[m]
                         for m in range(8) if not m & (1 << i)])
            for i in range(3)}


def shapley_components(values):
    """Average over all six factor orders, in the input's original units."""
    x = _factor_values(values)
    result = np.zeros((3, *x.shape[1:]), dtype=np.float64)
    for i in range(3):
        for m in range(8):
            if m & (1 << i):
                continue
            count = m.bit_count()
            weight = math.factorial(count) * math.factorial(2-count) / 6
            result[i] += weight * (x[m | (1 << i)] - x[m])
    if not np.allclose(result.sum(axis=0), x[7]-x[0], rtol=1e-12, atol=1e-8):
        raise ValueError('factor allocation lost endpoint efficiency')
    return result


def parse_factorial(lines, expected):
    """Strict integer-tick cube [arm,source,deal_cluster,hero_seat]."""
    if (expected.get('version') != 'zoom8-factorial-attribution-v1'
            or expected.get('fields') != FIELDS
            or expected.get('factor_order') != FACTORS
            or expected.get('original_bb_ticks') != 200):
        raise ValueError('unsupported factorial protocol')
    n = expected.get('clusters_per_field')
    if type(n) is not int or not 1 <= n <= 65536:
        raise ValueError('invalid independent cluster count')
    stream = iter(lines)
    try:
        protocol = json.loads(next(stream))
    except StopIteration as e:
        raise ValueError('missing protocol') from e
    if (not isinstance(protocol, dict) or protocol.get('type') != 'protocol'
            or any(protocol.get(k) != v for k,v in expected.items())):
        raise ValueError('frozen factorial protocol mismatch')
    cube = np.zeros((8,3,n,8), dtype=np.int64)
    seen = set(); summaries = {}; integrity = False
    for line in stream:
        row = json.loads(line)
        if not isinstance(row, dict) or integrity:
            raise ValueError('unexpected data after integrity receipt')
        kind = row.get('type')
        if kind in ('cluster', 'summary'):
            arm = row.get('arm_mask')
            if type(arm) is not int or not 0 <= arm < 8:
                raise ValueError('invalid factor mask')
            for counter in ('illegal_count', 'conservation_failures'):
                if type(row.get(counter)) is not int or row[counter] != 0:
                    raise ValueError('illegal action or invalid settlement')
        if kind == 'cluster':
            field = row.get('field'); cluster = row.get('cluster')
            if (field not in FIELDS or type(cluster) is not int
                    or not 0 <= cluster < n or row.get('complete_hands') != 8):
                raise ValueError('invalid full-deal cluster')
            f = FIELDS.index(field); key = (arm,f,cluster)
            if key in seen:
                raise ValueError('duplicate factor cluster')
            ticks = row.get('returns_ticks'); bb = row.get('returns_original_bb')
            rake = row.get('rake_ticks')
            if (not isinstance(ticks,list) or len(ticks) != 8
                    or any(type(t) is not int or not -(1<<63) <= t < (1<<63) for t in ticks)
                    or not isinstance(bb,list) or len(bb) != 8
                    or any(type(b) not in (int,float) or not math.isfinite(b)
                           or abs(b-t/200) > 1e-9 for b,t in zip(bb,ticks))
                    or not isinstance(rake,list) or len(rake) != 8
                    or any(type(t) is not int or not 0 <= t <= 2000 for t in rake)):
                raise ValueError('invalid tick/original-BB/rake values')
            cube[arm,f,cluster] = ticks; seen.add(key)
        elif kind == 'summary':
            if arm in summaries or row.get('complete_hands') != 24*n:
                raise ValueError('duplicate or incomplete arm summary')
            summaries[arm] = row
        elif kind == 'model_integrity':
            if (row.get('unchanged_after_evaluation') is not True
                    or row.get('model_manifest_sha256') != expected['model_manifest_sha256']):
                raise ValueError('frozen model integrity mismatch')
            integrity = True
        else:
            raise ValueError('unknown factorial record type')
    if len(seen) != 24*n or len(summaries) != 8 or not integrity:
        raise ValueError('incomplete factorial data')
    for arm,summary in summaries.items():
        validate_summary(summary,cube[arm],n)
    return cube, summaries


def _integer_tensor(value,shape,bound,signed=False):
    def check(v,dims):
        if not dims:
            if type(v) is not int or not (-bound if signed else 0)<=v<=bound:
                raise ValueError('invalid summary integer value')
        else:
            if not isinstance(v,list) or len(v)!=dims[0]:raise ValueError('invalid summary dimensions')
            for item in v:check(item,dims[1:])
    check(value,shape)
    return np.asarray(value,dtype=np.int64)


def validate_summary(summary,cube,n):
    for key,expected in dict(counter_order=['decisions','matched','empty_uniform','missing_uniform'],
            action_order=['fold','check_call','raise'],support_order=['matched','empty_uniform','missing_uniform'],
            last_hero_street_order=['preflop','flop','turn','river','no_hero_decision']).items():
        if summary.get(key)!=expected:raise ValueError('mechanism counter semantics changed')
    limit=8*n*4096
    counts=_integer_tensor(summary.get('counts'),(3,4,4),limit)
    actions=_integer_tensor(summary.get('action_counts'),(3,4,3),limit)
    terminal=_integer_tensor(summary.get('terminal_engine_street_counts'),(3,4),limit)
    last=_integer_tensor(summary.get('last_hero_street_counts'),(3,5),limit)
    returns=_integer_tensor(summary.get('last_hero_street_returns_ticks'),(3,5),8*n*320000,True)
    transitions=_integer_tensor(summary.get('support_transitions'),(3,4,3,3),limit)
    routing=_integer_tensor(summary.get('uninformed_routing_action_disagreements'),(3,4),limit)
    if (not np.array_equal(counts[:,:,0],counts[:,:,1:].sum(axis=2))
            or not np.array_equal(counts[:,:,0],actions.sum(axis=2))
            or np.any(terminal.sum(axis=1)!=8*n) or np.any(last.sum(axis=1)!=8*n)
            or np.any(transitions[:,0]) or np.any(routing[:,0])
            or not np.array_equal(transitions[:,1:].sum(axis=(2,3)),counts[:,1:,0])
            or np.any(routing>transitions[:,:,1:,1:].sum(axis=(2,3)))):
        raise ValueError('mechanism counter accounting mismatch')
    for field in range(3):
        if sum(map(int,returns[field]))!=sum(map(int,cube[field].ravel())):
            raise ValueError('street-group payoff totals differ from raw outcomes')


def validate_endpoints(cube, early, late):
    x = np.asarray(cube); e = np.asarray(early); l = np.asarray(late)
    if (x.ndim != 4 or x.shape[0:2] != (8,3) or x.shape[3] != 8
            or e.shape != x.shape[1:] or l.shape != e.shape
            or any(v.dtype.kind != 'i' for v in (x,e,l))
            or not np.array_equal(x[0], e) or not np.array_equal(x[7], l)):
        raise ValueError('historical pure endpoint payoff mismatch')


def analyze_factorial(cubes):
    """Exploratory fixed-opponent effects, conditional on the three trained seeds."""
    from .audit_growth300k import paired_ci
    x=np.asarray(cubes)
    if (x.ndim!=5 or x.shape[:3]!=(3,8,3) or x.shape[-1]!=8
            or x.shape[3]<2 or x.dtype.kind!='i'):
        raise ValueError('three-seed integer-tick factorial cube required')
    values=np.moveaxis(x,1,0)
    def stats(v):
        return dict(overall=paired_ci(v),
                    by_source={f:paired_ci(v[:,i:i+1]) for i,f in enumerate(FIELDS)},
                    by_seed={str(s):paired_ci(v[i:i+1]) for i,s in enumerate((11,22,33))})
    effects=shapley_components(values);conditional=conditional_contrasts(values)
    interactions={}
    for i in range(3):
        for j in range(i+1,3):
            mask=(1<<i)|(1<<j)
            interactions[f'{FACTORS[i]}:{FACTORS[j]}']=[dict(background_mask=m,
                **stats(values[m|mask]-values[m|(1<<i)]-values[m|(1<<j)]+values[m]))
                for m in range(8) if not m&mask]
    return dict(scope='diagnostic replay of historical deals; exploratory conditional model effects, not a new blind acceptance',
                factor_semantics=dict(preflop_late='use late preflop mean',
                    old_informed_post_late='late policy at postflop states informed by the early model',
                    old_uninformed_post_late='late policy at early-uninformed postflop states; includes new information AND fallback lookup/sampling routing; not pure coverage learning'),
                interval_scope='paired independent full-deal clusters; conditional fixed3seeds; descriptive intervals without multiplicity adjustment',
                endpoint_delta=stats(values[7]-values[0]),
                arms={str(m):stats(values[m]) for m in range(8)},
                shapley={f:stats(effects[i]) for i,f in enumerate(FACTORS)},
                conditional={f:[dict(background_mask=m,**stats(v))
                    for m,v in zip([m for m in range(8) if not m&(1<<i)],conditional[i])]
                    for i,f in enumerate(FACTORS)},interactions=interactions,
                three_way=stats(values[7]-values[6]-values[5]-values[3]+values[4]+values[2]+values[1]-values[0]))


def _environment(validate=True):
    import os,time
    from pathlib import Path
    root=Path(os.environ.get('ZOOM8_ATTRIBUTION_ROOT','E:/eightzoom/outputs/zoom8-growth1m-v1-attribution'))
    if root.parent.resolve()!=Path('E:/eightzoom/outputs').resolve() or not root.name.startswith('zoom8-growth1m-v1-attribution'):
        raise ValueError('canonical attribution output root required')
    auth=json.loads((root/'authorization.json').read_bytes())
    deadline=authorized_deadline(auth,time.time() if validate else auth.get('approved_epoch'))
    os.environ['ZOOM8_CORRECTED_GROWTH_ROOT']=str(root)
    from . import growth1m as g
    if g.ROOT!=root or g.AUTHORIZATION!=auth:
        raise ValueError('supervision module imported with another frozen root')
    g.DEADLINE=deadline
    g.setup()
    return root,auth,g


def _child(root,g,mode):
    import os,subprocess,sys,psutil
    env=g.jobs.job_environment();env['ZOOM8_ATTRIBUTION_ROOT']=str(root)
    with (root/(mode+'.stdout.log')).open('xb') as out,(root/(mode+'.stderr.log')).open('xb') as err:
        return subprocess.Popen([sys.executable,'-X','utf8','-u','-m',__spec__.name,mode,
                                 str(os.getpid()),repr(psutil.Process().create_time())],
            cwd=g.jobs.REPO,env=env,stdout=out,stderr=err,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run(confirmation=False):
    import os,time,shutil,psutil
    from pathlib import Path
    from .readiness_calibration import write_new,sha
    from .growth50k import sources
    from .growth_disk import mark_inheritable
    from .audit_growth300k import learned
    root,auth,g=_environment()
    if (root/'run-started.json').exists():raise ValueError('existing run is immutable; no automatic restart')
    source=root.parent/'zoom8-growth1m-v1-r3'
    old_freeze=json.loads((source/'final-freeze.json').read_bytes())
    replication=json.loads((root/'replication-freeze.json').read_bytes()) if confirmation else None
    n,deck=study_parameters(old_freeze,replication)
    (root/'jobs').mkdir();(root/'release').mkdir();mark_inheritable(root)
    write_new(root/'run-started.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),epoch=time.time()))
    write_new(root/'budget.json',dict(started=time.time(),deadline=auth['deadline'],authorization=auth,
        prior_allocated_bytes=g.added(),rss_max=14*g.jobs.GIB,available_min=4*g.jobs.GIB,disk_min=80*g.jobs.GIB,new_bytes_max=40*g.jobs.GIB))
    write_new(root/'protocol-initial.json',dict(factors=FACTORS,seeds=[11,22,33],clusters=n,deck_seed=deck,
        old_deals_diagnostic_only=not confirmation,independently_frozen_deals=confirmation,
        comparison_masks=[0,6,7] if confirmation else list(range(8)),
        new_training=0,new_policy_exports=0,model_manifest_sha256=old_freeze['model_hashes'],
        endpoint_rule='same native binary proven against every original tick/rake in diagnostic study' if confirmation else 'arm0 and arm7 must match every original tick for all fields/clusters/seats',
        trace_rule='first64clusters/source,hero=cluster%8,all8factorarms;hard128MiBperseed',
        quality_gates_unchanged=True,no_source_specific_patch=True))
    watcher=_child(root,g,'watchdog');sentinel=None;finished=[];outcome=dict(status='INCONCLUSIVE',reason='not completed')
    try:
        log=root/'parent-watchdog.jsonl';wait_start=time.monotonic()
        while not log.exists() or not log.stat().st_size:
            if watcher.poll() is not None or time.monotonic()-wait_start>10:raise RuntimeError('monitor startup failed')
            time.sleep(.05)
        g.jobs.PARENT_CHECK=lambda:g.watchdog_health(watcher,log)
        sentinel=_child(root,g,'sentinel')
        if g.DEADLINE-time.time()<3*900+300:raise RuntimeError('insufficient time for complete3seed replay')
        if g.added()+int(1.5*g.jobs.GIB)>40*g.jobs.GIB:raise RuntimeError('cannot reserve bounded replay files within cumulative40GiB')
        g.jobs.execute('build-attribution',['cargo','build','--release','--offline','--locked','--manifest-path',
            g.jobs.REPO/'learning/zoom8_average_v2/Cargo.toml','--bin','attribute_growth','--target-dir',g.BUILD,'-j','2'],600)
        shutil.copy2(g.BUILD/'release/attribute_growth.exe',root/'release/attribute_growth.exe')
        if confirmation and sha(root/'release/attribute_growth.exe')!=replication.get('native_executable_sha256'):
            raise ValueError('replication changed the endpoint-proven native executable')
        frozen={str(root/'authorization.json'):sha(root/'authorization.json'),str(root/'release/attribute_growth.exe'):sha(root/'release/attribute_growth.exe')}
        if confirmation:
            frozen[str(root/'replication-freeze.json')]=sha(root/'replication-freeze.json')
        for seed in (11,22,33):
            for stage in (500000,1000000):
                p=source/f'seed-{seed}/manifest-{stage}.json'
                if sha(p)!=old_freeze['model_hashes'][str(p)]:raise ValueError('frozen manifest changed')
                frozen[str(p)]=sha(p)
                p=source/f'final-{seed}-{stage}.jsonl';frozen[str(p)]=sha(p)
        frozen[str(source/'final-freeze.json')]=sha(source/'final-freeze.json')
        write_new(root/'inputs-freeze.json',frozen)
        source_hashes=sources();source_hashes.update({str(p.relative_to(g.jobs.REPO)):sha(p)
            for p in [g.jobs.REPO/'verification/zoom8_selfplay/regression_attribution.py',g.jobs.REPO/'learning/zoom8_average_v2/src/attribute_growth.rs',g.jobs.REPO/'candidate/src/eval.rs']})
        write_new(root/'source-freeze.json',source_hashes)
        for name,digest in source_hashes.items():
            dst=root/'frozen-sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(g.jobs.REPO/name,dst)
            if sha(dst)!=digest:raise ValueError('source changed during snapshot')
        cubes=[];observed=[]
        for i,seed in enumerate((11,22,33)):
            remaining=g.DEADLINE-time.time()
            if remaining<max([900,*observed])*(3-i)+180:raise RuntimeError('remaining3seed work cannot fit approved window')
            parent,native=command_budget(remaining)
            early=source/f'seed-{seed}/manifest-500000.json';late=source/f'seed-{seed}/manifest-1000000.json'
            out=root/f'seed-{seed}.jsonl';trace=root/f'trace-{seed}.jsonl'
            g.jobs.execute(f'replay-{seed}',[root/'release/attribute_growth.exe',early,late,g.BUCKETS,n,deck,out,trace,native],parent)
            expected=dict(version='zoom8-factorial-attribution-v1',seed=seed,deck_seed=deck,clusters_per_field=n,
                fields=FIELDS,original_bb_ticks=200,factor_order=FACTORS,
                model_manifest_sha256=dict(early=old_freeze['model_hashes'][str(early)],late=old_freeze['model_hashes'][str(late)]))
            with out.open() as stream:cube,summary=parse_factorial(stream,expected)
            if not confirmation:
                e=learned(source/f'final-{seed}-500000.jsonl',str(early),n)[0]
                l=learned(source/f'final-{seed}-1000000.jsonl',str(late),n)[0]
                validate_endpoints(cube,e,l)
            write_new(root/f'{"schema" if confirmation else "endpoint"}-verified-{seed}.json',
                dict(passed=True,seed=seed,historical_endpoint_test=not confirmation,
                     every_tick_equal=True if not confirmation else None,
                     complete_endpoint_hands=48*n,summary=summary,data_sha256=sha(out),trace_sha256=sha(trace)))
            cubes.append(cube);finished.append(seed)
            observed.append(json.loads((root/f'jobs/replay-{seed}.result.json').read_bytes())['wall_seconds'])
        reason=g.jobs.check()
        if reason:raise RuntimeError(reason)
        report=analyze_factorial(np.stack(cubes))
        if not confirmation:
            original=json.loads((source/'independent-result.json').read_bytes())['delta_1m_minus500k'];actual=report['endpoint_delta']['overall']
            if abs(actual['net_bb100']-original['net_bb100'])>1e-9 or any(abs(a-b)>1e-9 for a,b in zip(actual['ci95'],original['ci95'])):
                raise ValueError('replayed endpoint aggregate differs from original audited study')
        else:
            report['scope']='new frozen-deck mechanism replication; compare only predeclared0/6/7; rollback control6 is not a newly trained or CFR-average policy'
            report['comparison_masks']=[0,6,7]
        write_new(root/'factorial-analysis.json',report)
        if any(sha(Path(p))!=h for p,h in frozen.items()):raise ValueError('frozen inference inputs changed')
        if any(sha(g.jobs.REPO/p)!=h for p,h in source_hashes.items()):raise ValueError('source changed during replay')
        outcome=dict(status='REPLICATION_COMPLETE' if confirmation else 'DIAGNOSTIC_COMPLETE',causal_replay_validated=not confirmation,completed_seeds=finished,
            original_study_immutable=True,new_training=0,production_fix_applied=False,
            reason='frozen-deck mechanism replication complete' if confirmation else 'factorial attribution complete; no strategy promotion or repair conclusion implied')
    except BaseException as e:
        outcome=dict(status='INCONCLUSIVE',reason=str(e),completed_seeds=finished);raise
    finally:
        write_new(root/'completion.json',dict(epoch=time.time()));receipts=[]
        watcher.wait(timeout=15)
        if sentinel is not None:sentinel.wait(timeout=15)
        for name in ('parent-watchdog-result.json','sentinel-watchdog-result.json'):
            p=root/name
            if p.exists():receipts.append(json.loads(p.read_bytes()))
        if len(receipts)!=2 or any(r['stop'] for r in receipts) or time.time()>=g.DEADLINE:
            outcome=dict(status='INCONCLUSIVE',reason='resource/deadline stop or missing monitor receipt',completed_seeds=finished)
        write_new(root/'replay-result.json',outcome)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='run':run()
    elif len(sys.argv)>1 and sys.argv[1]=='confirm':run(confirmation=True)
    elif len(sys.argv)==4 and sys.argv[1] in ('watchdog','sentinel'):
        _,_,g=_environment(validate=False);g.supervise(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
    else:raise SystemExit('Use run only after explicit fresh compute approval; watchdog modes are controller-owned.')
