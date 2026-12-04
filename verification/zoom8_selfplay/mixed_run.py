"""Operate a versioned eight-seat 50–300BB training job on a local Windows or Linux host."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import psutil
if __package__:
    from .cpu_workers import available_workers
else:
    from cpu_workers import available_workers

GIB = 1024**3
MIN_RAM, MIN_DISK = 4*GIB, 50*GIB
PROFILE = 'zoom8-mixed-depth-v1'
PROFILES = {'v1': PROFILE, 'v2':'zoom8-mixed-depth-v2', 'v3':'zoom8-mixed-depth-v3', 'v4':'zoom8-mixed-depth-v4',
            'v5':'zoom8-mixed-depth-v5', 'v6':'zoom8-mixed-depth-v6',
            'fixed200':'zoom8-fixed-200bb-compact-v2'}
# The older standalone CLI is distributed as tool/mixed_run.py.
BUNDLE = Path(__file__).resolve().parents[2 if __package__ else 1]
SUFFIX = '.exe' if os.name == 'nt' else ''


def capacity(available, free, cpus, threads, store):
    threads = cpus if threads in (0,-1) else threads
    if not 1 <= threads <= cpus:
        raise ValueError(f'本进程可用 {cpus} 个逻辑处理器，线程数超出范围')
    if free <= MIN_DISK:
        raise ValueError('磁盘已到 50 GiB 保护线')
    # Upper planning allowance for native index power-of-two rounding, plus non-store data.
    overhead = 2*GIB + threads*32*1024**2
    room = available - MIN_RAM - overhead
    if store is None:
        store = math.floor(room/(2*10**9)*10)/10
    if not math.isfinite(store) or store <= 0 or 2*store*10**9 > room:
        raise ValueError('可用内存不足以容纳所选策略表、运行开销及 4 GiB 系统余量')
    return dict(threads=threads, store_gb=store, planned_peak_bytes=math.ceil(2*store*10**9)+overhead,
                available_ram_bytes=available, free_disk_bytes=free, ram_floor_bytes=MIN_RAM,
                disk_floor_bytes=MIN_DISK, estimate='RAM allowance for this process; measure real peak on this host')


def pressure(available, free):
    if available <= MIN_RAM or free <= MIN_DISK:
        return 'hard_stop'
    if available <= MIN_RAM+GIB or free <= MIN_DISK+2*GIB:
        return 'save'
    return 'ok'


def latest(directory, profile=PROFILE):
    last, marker = 0, {}
    for candidate in directory.glob('checkpoint-*'):
        n = candidate.name.removeprefix('checkpoint-')
        path = candidate/'complete.json'
        if n.isdecimal() and path.is_file():
            record = json.loads(path.read_bytes())
            if int(n)!=record['iteration'] or record['rules']!=profile:
                raise ValueError(f'存档配置或迭代标记不符 {path}')
            if int(n)>last:
                last, marker = int(n), record
    return last, marker


def child_environment(buckets, stop, threads, store_gb):
    env = {k:v for k,v in os.environ.items() if not k.startswith('ZOOM8_')}
    env.update(ZOOM8_BUCKETS=str(buckets.resolve()), ZOOM8_STOP_FILE=str(stop.resolve()),
               ZOOM8_THREADS=str(threads), ZOOM8_STORE_GB=str(store_gb))
    return env


def host_plan(a):
    parent = a.run.resolve()
    while not parent.exists():
        parent = parent.parent
    return capacity(psutil.virtual_memory().available, shutil.disk_usage(parent).free, available_workers(),
                    a.threads, a.store_gb)


def report(value):
    print(json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)


def validated_config(path, expected=None):
    c = json.loads(path.read_bytes())
    g, model = c['game'], c['mixed_depth']
    fixed = c['format']==PROFILES['fixed200']
    five_bb = c['format']==PROFILES['v6']
    cap_bb = 5 if five_bb else 10
    bounds=[40000,40000] if fixed else [10000,60000]
    if (c['format'] not in PROFILES.values() or (expected and c['format']!=expected)
        or [g['players'],g['sb'],g['bb'],g['rake_bps'],g['cap_bb'],g['rake_preflop']]
        !=[8,100,200,500,cap_bb,False] or [model['min_ticks'],model['max_ticks']]!=bounds
        or five_bb and (model.get('rake_bps'),model.get('rake_cap_bb'),model.get('rake_preflop'))!=(500,cap_bb,False)
        or fixed and (g['stacks']!=[40000]*8 or model['sampler']!='fixed-200bb-eight-seats-v1')):
        raise ValueError('训练配置与所选八人桌筹码规则不一致')
    return c


def train(a):
    job = a.run.resolve()
    if not a.trainer.is_file() or not a.buckets.is_dir():
        raise ValueError('需要本机 Release 训练器和真实桶表目录')
    plan = host_plan(a)
    report(plan)
    if not 0 < a.target <= a.planned or not 0 <= a.seed < 2**64:
        raise ValueError('迭代目标必须在本轮总训练日程内，种子须为无符号 64 位整数')
    job.mkdir(parents=True,exist_ok=True)
    setup, checkpoints = job/'setup.json', job/'checkpoints'
    if (job/'STOP').exists():
        raise ValueError('本任务的 STOP 标记已设置')
    profile=PROFILES[a.profile]
    if not setup.exists():
        initializer={'v1':'init-mixed','v2':'init-mixed-v2','v3':'init-mixed-v3','v4':'init-mixed-v4',
                     'v5':'init-mixed-v5','v6':'init-mixed-v6', 'fixed200':'init-fixed200-v2'}[a.profile]
        subprocess.run([a.trainer,initializer,setup,a.buckets,str(a.seed),str(a.planned),
                        str(plan['threads']),str(plan['store_gb'])],check=True)
    config = validated_config(setup,profile)
    if (config['seed'],config['planned_iterations'])!=(a.seed,a.planned):
        raise ValueError('该目录中的随机种子或学习日程与请求不同，请使用相应任务目录')
    last, _ = latest(checkpoints,profile)
    if last > a.target:
        raise ValueError('目录中已存在更新的存档')
    if last == a.target:
        report(dict(status='already_committed',iteration=last))
        return
    if pressure(plan['available_ram_bytes'],plan['free_disk_bytes'])!='ok':
        raise ValueError('当前资源已接近保护线，无法安全启动')
    run_id=uuid.uuid4().hex[:12]
    stop = job/('halt-'+run_id)
    log = job/('native-'+run_id+'.log')
    env = child_environment(a.buckets,stop,plan['threads'],plan['store_gb'])
    # The learning horizon is supplied by the user. The supervisor handles external stops.
    command=[a.trainer,'train',setup,checkpoints,str(a.target),str(60*60*24*365*10)]
    start=time.monotonic()
    peak=0
    min_ram, min_disk=plan['available_ram_bytes'],plan['free_disk_bytes']
    why=None
    cpu=0.
    with log.open('xb') as output, subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,env=env) as proc:
        watch=psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                try:
                    available=psutil.virtual_memory().available
                    free=shutil.disk_usage(job).free
                    min_ram,min_disk=min(available,min_ram),min(free,min_disk)
                    state=pressure(available,free)
                    if state=='hard_stop':
                        why='resource_floor'; proc.kill(); break
                    if why is None and (state=='save' or (job/'STOP').exists()):
                        why='user_stop' if (job/'STOP').exists() else 'save_before_resource_floor'
                        stop.touch(exist_ok=True)
                    try:
                        peak=max(peak,watch.memory_info().rss)
                        clock=watch.cpu_times();cpu=max(cpu,clock.user+clock.system)
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(.3)
                except KeyboardInterrupt:
                    if why is not None:
                        raise
                    why='user_interrupt'; stop.touch(exist_ok=True)
        finally:
            if proc.poll() is None and why=='resource_floor':
                proc.kill()
        exitcode=proc.wait()
    final,marker=latest(checkpoints,profile)
    if why is None and final!=a.target:
        why='trainer_capacity' if marker.get('full') or marker.get('resource_halt') else 'incomplete'
    status=dict(profile=profile,seed=a.seed,planned=a.planned,requested=a.target,initial=last,iteration=final,
                stop_reason=why or 'target',exitcode=exitcode,wall_seconds=time.monotonic()-start,
                cpu_seconds=cpu,peak_rss_bytes=peak,min_available_ram_bytes=min_ram,min_free_disk_bytes=min_disk,
                threads=plan['threads'],store_gb=plan['store_gb'],native_log=log.name,
                finished_utc=datetime.now(timezone.utc).isoformat())
    with (job/('session-'+run_id+'.json')).open('x',encoding='utf8') as stream:
        json.dump(status,stream,indent=2,allow_nan=False)
    report(status)
    if exitcode or final!=a.target and why not in ('user_interrupt','user_stop'):
        raise RuntimeError(f'训练在 {final} 停止，详见 {log}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for action in ('preflight','train','export','status'):
        cmd=sub.add_parser(action)
        cmd.add_argument('--run',required=True,type=Path,help='model job directory')
        if action in ('train','export'):
            cmd.add_argument('--trainer',type=Path,default=BUNDLE/'bin'/('zoom8_mccfr'+SUFFIX))
        if action in ('train','preflight'):
            cmd.add_argument('--threads',type=int,default=0,help='0 or -1 uses available logical CPUs')
            cmd.add_argument('--store-gb',type=float,help='optional decimal GB for native strategy store')
        if action=='train':
            cmd.add_argument('--profile', choices=tuple(PROFILES), default='v1',help='versioned mixed public-state representation')
            cmd.add_argument('--buckets',type=Path,default=BUNDLE/'buckets')
            for key in ('seed','planned','target'):
                cmd.add_argument('--'+key,type=int,required=True)
        if action=='export':
            cmd.add_argument('--output',type=Path,required=True,help='new exported policy file')
            cmd.add_argument('--iteration',type=int,help='default uses newest committed checkpoint')
    a=p.parse_args()
    if a.action=='train':
        train(a)
    elif a.action=='preflight':
        report(host_plan(a))
    else:
        checkpoints=a.run.resolve()/'checkpoints'
        cfg=a.run/'setup.json'
        profile=validated_config(cfg)['format'] if cfg.exists() else PROFILE
        n,marker=latest(checkpoints,profile)
        if a.action=='status':
            report(dict(iteration=n,marker=marker,stop_requested=(a.run/'STOP').exists()))
        else:
            selected=a.iteration if a.iteration is not None else n
            path=checkpoints/f'checkpoint-{selected}'
            if selected<=0 or not (path/'complete.json').is_file():
                raise ValueError('没有符合条件的完整存档可供导出')
            validated_config(a.run/'setup.json')
            subprocess.run([a.trainer,'export-average',path,a.output],check=True)


if __name__=='__main__':
    main()
