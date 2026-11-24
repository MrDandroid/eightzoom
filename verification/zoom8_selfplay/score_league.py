"""Strict paired full-deck statistics against frozen historical Blueprint opponents."""
import json
import math
from pathlib import Path
import re
import statistics
from .campaign import sha
from .jobs import save

SOURCES=('positive','empty','missing','shape','uniform','fold_free_check')
ROLES=('hero','opponent')


def diagnostics(row,arm):
    for key in ('illegal_count','conservation_failures','shape_mismatch_count'):
        assert key in row and type(row[key])is int and row[key]==0
    result={}
    for role in ROLES:
        dk=role+'_decisions_by_street';sk=role+'_source_counts_by_street'
        assert dk in row and sk in row
        decisions=row[dk];sources=row[sk]
        assert len(decisions)==len(sources)==4
        for count,source in zip(decisions,sources):
            assert type(count)is int and count>=0 and set(source)==set(SOURCES)
            assert all(type(v)is int and v>=0 for v in source.values())
            assert sum(source.values())==count and source['shape']==0
            allowed={arm}if role=='hero'and arm in ('uniform','fold_free_check')else{'positive','empty','missing'}
            assert all(v==0 for k,v in source.items()if k not in allowed)
        result[dk]=decisions;result[sk]=sources
    return result


def interval(values):
    assert len(values)>=2 and all(math.isfinite(v)for v in values)
    value=statistics.fmean(values)*100
    se=statistics.stdev(values)*100/math.sqrt(len(values))
    return dict(net_bb100=value,ci95=[value-1.96*se,value+1.96*se],se_bb100=se,independent_deal_clusters=len(values))


def tails(values):
    values=sorted(values);mass=len(values)*.1;whole=int(mass)
    total=sum(values[:whole])+(mass-whole)*values[min(whole,len(values)-1)]
    return dict(cvar10_bb=total/mass,worst10_mean_bb=statistics.fmean(values[:math.ceil(mass)]),worst_hand_bb=values[0])


def score(path):
    protocol=None;rows={};integrity={};summary=None
    with Path(path).open(encoding='utf-8')as stream:
        for line in stream:
            row=json.loads(line)
            if row['type']=='protocol':assert protocol is None;protocol=row
            elif row['type']=='cluster':
                key=(row['arm'],row['field'],row['cluster']);assert key not in rows
                rows[key]=row
            elif row['type']=='summary':assert summary is None;summary=row
            elif row['type']=='model_integrity':
                assert row['arm']not in integrity;integrity[row['arm']]=row
            else:raise AssertionError('Unexpected league record type')
    assert protocol and summary and protocol['teacher_used']is False
    fields=protocol['fields'];models=protocol['models'];controls=protocol['controls']
    assert fields==['reference_seed_11','reference_seed_22','reference_seed_33']
    assert controls==['uniform','fold_free_check']and len(models)==len(set(models))==6
    references=protocol['references'];assert set(references)==set(fields)
    hashes=protocol['model_sha256'];assert set(hashes)==set(models)|set(references.values())
    assert all(re.fullmatch('[0-9a-f]{64}',h)for h in hashes.values())
    assert set(integrity)==set(hashes)
    for name,digest in hashes.items():
        assert integrity[name]['sha256']==digest and integrity[name]['unchanged_after_evaluation']is True
    n=protocol['clusters_per_field'];assert type(n)is int and n>=2
    game=protocol['configuration']['game']
    assert game['bb']==200 and game['players']==8 and game['rake_bps']==500 and game['cap_bb']==5
    assert game['sb']==100 and game['stacks']==[40000]*8 and game['rake_preflop']is False
    arms=controls+models;assert len(rows)==len(arms)*len(fields)*n
    assert summary['accepted']is True
    for key in ('illegal_count','conservation_failures','shape_mismatch_count','selfplay_identity_errors'):assert summary[key]==0
    assert summary['complete_hands']==len(rows)*8
    data={};checked=0
    aggregates={role+'_decisions_by_street':[0]*4 for role in ROLES}
    aggregates.update({role+'_source_counts_by_street':[dict.fromkeys(SOURCES,0)for _ in range(4)]for role in ROLES})
    for arm in arms:
        data[arm]={}
        for field in fields:
            data[arm][field]=[]
            for cluster in range(n):
                row=rows[(arm,field,cluster)];ticks=row['returns_ticks'];rake=row['rake_ticks']
                detail=diagnostics(row,arm)
                for role in ROLES:
                    dk=role+'_decisions_by_street';sk=role+'_source_counts_by_street'
                    for street in range(4):
                        aggregates[dk][street]+=detail[dk][street]
                        for source in SOURCES:aggregates[sk][street][source]+=detail[sk][street][source]
                assert len(ticks)==len(rake)==len(row['returns_original_bb'])==8
                assert all(type(v)is int and -40000<=v<=280000 for v in ticks)
                assert all(type(v)is int and 0<=v<=1000 for v in rake)
                assert all(math.isfinite(v)and abs(v-t/200)<1e-10 for v,t in zip(row['returns_original_bb'],ticks))
                if arm in hashes and hashes[arm]==hashes[references[field]]:
                    assert len(set(rake))==1 and sum(ticks)+rake[0]==0,'Matching-policy rotation identity failed'
                    checked+=1
                data[arm][field].append([v/200 for v in ticks])
    expected_identity=n*sum(hashes[a]==hashes[references[f]]for a in models for f in fields)
    assert checked==summary['selfplay_identity_checked_clusters']==expected_identity
    for key,expected in aggregates.items():assert summary.get(key)==expected,'Summary diagnostics do not match every completed cluster'
    grouped={}
    for arm in models:
        match=re.search(r'(?:^|/)seed-(11|22|33)/average-dense-(200000|750000)\.bin$',arm.replace('\\','/'))
        assert match,'Unexpected frozen checkpoint identity'
        coordinate=(int(match[1]),int(match[2]));assert coordinate not in grouped;grouped[coordinate]=arm
    assert set(grouped)=={(seed,stage)for seed in (11,22,33)for stage in (200000,750000)}
    for field,seed in zip(fields,(11,22,33)):assert references[field]==grouped[(seed,200000)]
    def point(arm,field,cluster):return statistics.fmean(data[arm][field][cluster])
    def member_point(members,field,cluster):return statistics.fmean(point(a,field,cluster)for a in members)
    def report(left,right=None):
        def value(field,i):
            v=member_point(left,field,i)
            return v if right is None else v-member_point(right,field,i)
        return dict(overall=interval([statistics.fmean(value(f,i)for f in fields)for i in range(n)]),
                    by_reference={f:interval([value(f,i)for i in range(n)])for f in fields})
    policies={}
    for arm in arms:
        policies[arm]=dict(**report([arm]),tails=tails([v for f in fields for wallet in data[arm][f]for v in wallet]),
            by_position=[interval([statistics.fmean(data[arm][f][i][p]for f in fields)for i in range(n)])for p in range(8)])
    early=[grouped[(s,200000)]for s in (11,22,33)];late=[grouped[(s,750000)]for s in (11,22,33)]
    mixtures={}
    for name,members in (('early',early),('late',late)):
        mixtures[name]=dict(**report(members),members=members,
            tails=tails([v for a in members for f in fields for wallet in data[a][f]for v in wallet]))
    return dict(format='zoom8-historical-policy-paired-results-v1',raw_sha256=sha(path),protocol=protocol,
        independent_deal_clusters=n,policies=policies,equal_seed_mixtures=mixtures,
        per_seed_late_minus_early={str(s):report([grouped[(s,750000)]],[grouped[(s,200000)]])for s in (11,22,33)},
        pooled_late_minus_early=report(late,early),selfplay_identity_independently_checked_clusters=checked,
        summary=summary,independently_aggregated_diagnostics=aggregates,model_integrity=integrity,teacher_used=False,human_strength_evidence=False,
        limitations=['Nominal normal95% paired full-deck intervals; fields,seats and seeds within each deck are not independent samples.',
            'Historical opponent checkpoints share the learning architecture. They are not independent player populations or a test of human regulars.',
            'Mixture returns are expected seed choices per Hero hand; mixture tails concatenate actual member hand marginals.',
            'Missing/empty rows use explicit uniform actions; table presence does not prove effective strategy learning.',
            'No equilibrium, off-menu robustness or product-promotion claim.'])


def main():
    import sys
    assert len(sys.argv)==3
    output=Path(sys.argv[2]);assert not output.exists()
    result=score(sys.argv[1]);save(output,result)
    print(json.dumps(dict(scored=str(output),clusters=result['independent_deal_clusters'],
                         late_minus_early=result['pooled_late_minus_early']['overall'])))


if __name__=='__main__':main()
