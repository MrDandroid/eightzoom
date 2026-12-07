from pathlib import Path
import hashlib,json,struct
base=Path(__file__).resolve().parent
records=[]
def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def main():
    all_cfg=None
    for s in (11,22,33):
        ref=read(base.parents[1]/'v6-overlap-attribution-100m'/'historical'/f'seed-{s}-run.json')
        for i,stage in enumerate([7_000_000,100_000_000]):
            model=Path(ref['models'][i]);root=model.parents[2];cfg=root/'setup.json';c=read(cfg)
            archive='audit-checkpoints' if s!=11 and i==0 else 'checkpoints'
            ck=root/archive/f'checkpoint-{stage}'
            meta=read(Path(str(model)+'.export.json'));marker=read(ck/'complete.json')
            assert meta['policy_sha256']==ref['hashes'][i]==digest(model)
            assert c['format']==marker['rules']==meta['rules']=='zoom8-mixed-depth-v6'
            assert c['seed']==marker['seed']==meta['seed']==s
            assert stage==marker['iteration']==meta['iteration'] and meta['mode']=='average_or_uniform'
            assert marker['config_sha256']==meta['config_sha256']==digest(cfg)
            assert not marker['teacher_used'] and not marker['full'] and marker['collisions']==0
            for name,field in [('blueprint.bin','checkpoint_sha256'),('snapshots.sum','snapshot_sha256'),('preflop-fill.bin','preflop_fill_sha256')]:
                assert digest(ck/name)==marker[field]==meta[field]
            g=c['game'];md=c['mixed_depth']; assert g['players']==8 and (g['sb'],g['bb'],g['rake_bps'],g['cap_bb'],g['rake_preflop'])==(100,200,500,5,False)
            assert (md['ante_ticks'],md['live_utg_straddle_ticks'],md['min_ticks'],md['max_ticks'])==(0,400,10000,60000)
            assert c['bucket_hashes']==marker['bucket_hashes']==meta['bucket_hashes']
            for name,v in c['bucket_hashes'].items(): assert digest(Path(c['buckets'])/name)==v
            c2={k:v for k,v in c.items() if k!='seed'}
            if all_cfg is None: all_cfg=c2
            assert c2==all_cfg
            with model.open('rb') as f: magic,rows,slots=struct.unpack('<8sQQ',f.read(24))
            assert magic==b'PLBP4\0\0\0' and 24+18*rows+4*slots==model.stat().st_size
            records.append(dict(seed=s,stage=stage,model=str(model),sha256=digest(model),checkpoint_sha256=marker['checkpoint_sha256'],snapshots_sha256=marker['snapshot_sha256'],rows=rows,slots=slots,cfg=str(cfg)))
    assert len(set(x['sha256'] for x in records))==6
    (base/'model-identities.json').write_text(json.dumps(dict(models=records,rules=all_cfg['game'],mixed=all_cfg['mixed_depth'],buckets=all_cfg['buckets'],buckethashes=all_cfg['bucket_hashes'],verified=True),ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__': main()

