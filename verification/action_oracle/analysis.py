"""Diagnostic statistics; separates exact target checks from model-conditional EV."""
from __future__ import annotations
from collections import defaultdict
import itertools
import json
import math
import time


def paired_interval(differences):
    n=len(differences);mean=sum(differences)/n
    half=1.96*math.sqrt(sum((x-mean)**2 for x in differences)/(n-1)/n) if n>1 else None
    return {'n':n,'mean':mean,'lower95':mean-half if half is not None else None,'upper95':mean+half if half is not None else None}


def ranking_metrics(values,predictions,valid_pairs=None):
    chosen=max(range(len(values)),key=lambda i:predictions[i]);best=max(values)
    correct=0;count=0;wrong_weight=0.;total_weight=0.
    for a,b in itertools.combinations(range(len(values)),2):
        delta=values[a]-values[b]
        if abs(delta)<.25 or (valid_pairs is not None and (a,b) not in valid_pairs):continue
        right=(predictions[a]-predictions[b])*delta>0
        count+=1;correct+=right;total_weight+=abs(delta);wrong_weight+=abs(delta)*int(not right)
    errors=[p-v for p,v in zip(predictions,values)]
    return {'value_mae_bb':sum(abs(x) for x in errors)/len(errors),'value_bias_bb':sum(errors)/len(errors),
            'top1_correct':values[chosen]>=best-.05,'top1_opportunity_loss_bb':best-values[chosen],
            'pairwise_accuracy':correct/count if count else None,'ranked_pairs':count,
            'gap_weighted_ranking_error':wrong_weight/total_weight if total_weight else None}


def _mean(values):return sum(values)/len(values) if values else None
def _aggregate(rows):
    keys=['value_mae_bb','value_bias_bb','top1_correct','top1_opportunity_loss_bb','pairwise_accuracy','gap_weighted_ranking_error',
          'average_modal_top1_correct','average_root_opportunity_loss_bb','average_mass_on_near_best','average_mass_on_q_action',
          'teacher_gap_to_nn_menu_best_bb','student_gap_to_nn_menu_best_bb']
    out={'conditional_rows':len(rows),'public_states':len({r['case_id'] for r in rows})}
    for key in keys:out[key]=_mean([float(r[key]) for r in rows if r.get(key) is not None])
    out['ranked_pairs']=sum(r['ranked_pairs'] for r in rows)
    return out


def _enrich(reference,prediction,case,snapshot,seed,stage):
    from verification.action_oracle.state_ref import State
    s=State.replay(case);ids=[a['id'] for a in s.menu()];means=reference['means'];values=[means[str(i)] for i in ids]
    q=[prediction['q'][i]*100 for i in ids];p=dict(prediction['avg_probabilities']);best=max(values)
    valid=None;uncertain_pairs=0
    if reference.get('paired_terminal_bb'):
        valid=set();samples=reference['paired_terminal_bb']
        for a,b in itertools.combinations(range(len(ids)),2):
            ci=paired_interval([x-y for x,y in zip(samples[str(ids[a])],samples[str(ids[b])])])
            if ci['lower95']>0 or ci['upper95']<0:valid.add((a,b))
            else:uncertain_pairs+=1
    metrics=ranking_metrics(values,q,valid)
    maxp=max(range(len(ids)),key=lambda i:p[ids[i]]);qchosen=ids[max(range(len(ids)),key=lambda i:q[i])]
    effective=min(s.stacks[s.actor],max(s.stacks[i] for i in s.live if i!=s.actor))/max(1,sum(s.total))
    row={'case_id':case['id'],'seed':seed,'stage':stage,**case['case_metadata'],'range_profile':reference.get('range_profile'),'response_profile':reference.get('response_profile'),
         **metrics,'q_action':qchosen,'best_action_ids':[i for i,v in zip(ids,values) if v>=best-.05],
         'average_modal_top1_correct':values[maxp]>=best-.05,
         'average_root_opportunity_loss_bb':best-sum(p[i]*means[str(i)] for i in ids),
         'average_mass_on_near_best':sum(p[i] for i,v in zip(ids,values) if v>=best-.05),
         'average_mass_on_q_action':p[qchosen],
         'teacher_gap_to_nn_menu_best_bb':best-means['teacher'] if 'teacher' in means else None,
         'student_gap_to_nn_menu_best_bb':best-means['student'] if 'student' in means else None,
         'teacher_on_nn_menu':snapshot['teacher_action']['on_menu'],'student_on_nn_menu':snapshot['student_action']['on_menu'],
         'uncertain_mc_pairs_excluded':uncertain_pairs,'hero_spr':s.stacks[s.actor]/max(1,sum(s.total)),
         'maximum_effective_spr':effective,'spr_bucket':'below1' if effective<1 else '1to4' if effective<4 else '4plus',
         'target_alignment':'conditional finite-BR environment differs from historical NFSP training mixture' if s.street==3 else 'fixed continuation; NOT Q best-response truth'}
    return row


def _suit_report(cases,locked_cases,protocol):
    from verification.action_oracle.experiment import OUT,OLD,State,write_lines,run,lines,write,guard,ranges_for
    from verification.action_oracle.oracle_core import river_values
    import numpy as np
    allcases=cases+locked_cases;states=[State.replay(c) for c in allcases];observations=[];identities=[]
    maps=[(1,2,3,0),(3,2,1,0)]
    for case,state in zip(allcases,states):
        original=state.observation();observations.append(original);identities.append((case['id'],'normal'))
        for j,mapping in enumerate(maps):
            changed=state.clone();changed.holes=[[c//4*4+mapping[c%4] for c in pair] for pair in state.holes];changed.fullboard=[c//4*4+mapping[c%4] for c in state.fullboard]
            observations.append(changed.observation());identities.append((case['id'],f'equivalent{j}'))
        visible=state.holes[state.actor]+state.board;candidate=None
        relation=lambda seq:[[a%4==b%4 for b in seq] for a in seq]
        for index,c in enumerate(visible):
            for suit in range(4):
                replacement=c//4*4+suit
                v=visible.copy();v[index]=replacement
                if replacement not in visible and relation(v)!=relation(visible):candidate=(c,replacement);break
            if candidate:break
        if candidate:
            changed={k:list(v) if k!='history' else v for k,v in original.items()};old,new=candidate
            for channel in range(4):
                if changed['cards'][channel*52+old]:changed['cards'][channel*52+old]=0.;changed['cards'][channel*52+new]=1.;break
            observations.append(changed);identities.append((case['id'],'non_equivalent_structure_change'))
    write_lines(OUT/'suit-observations.jsonl',observations)
    results=[]
    for model in protocol['models']:
        guard();stem=f"suits-{model['seed']}-{model['stage']}"
        run([OLD,'zoom8-neural','infer','--checkpoint',model['path'],'--observation',OUT/'suit-observations.jsonl'],stem,60)
        outputs=lines(OUT/(stem+'.stdout.txt'));base={identity[0]:r for identity,r in zip(identities,outputs) if identity[1]=='normal'}
        rows=[]
        for identity,prediction in zip(identities,outputs):
            case_id,kind=identity
            if kind=='normal':continue
            source=base[case_id];p=dict(source['avg_probabilities']);pp=dict(prediction['avg_probabilities']);ids=list(p)
            q=lambda row:max(ids,key=lambda a:row['q'][a])
            entropy=lambda dist:-sum(v*math.log(max(v,1e-30)) for v in dist.values())
            row={'case_id':case_id,'test':kind,'q_mean_abs_change_bb':sum(abs(source['q'][a]-prediction['q'][a])*100 for a in ids)/len(ids),
                 'q_greedy_change':q(source)!=q(prediction),'average_tv':sum(abs(p[a]-pp[a]) for a in ids)/2,
                 'average_mode_change':max(p,key=p.get)!=max(pp,key=pp.get),'average_entropy_change_nats':entropy(pp)-entropy(p),
                 'greedy_policy_entropy_nats':0.}
            if case_id.startswith('locked-') and kind.startswith('equivalent'):
                row.update(locked_q_correct_before=q(source)==1,locked_q_correct_after=q(prediction)==1)
            rows.append(row)
        grouped={}
        for kind in sorted({r['test'] for r in rows}):
            rr=[r for r in rows if r['test']==kind]
            grouped[kind]={'count':len(rr),**{key:_mean([float(r[key]) for r in rr]) for key in ['q_mean_abs_change_bb','q_greedy_change','average_tv','average_mode_change','average_entropy_change_nats']},
                          'locked_unique_best_action_q_errors':sum(not r['locked_q_correct_after'] for r in rr if 'locked_q_correct_after' in r) if kind.startswith('equivalent') else None}
        results.append({'seed':model['seed'],'stage':model['stage'],'by_transformation':grouped,'observations':rows})
    # The independently declared opponent kernels and weighted worlds are suit-conjugate.
    reference_checks=[]
    for index in [0,12,24]:
        case=cases[index];state=states[index];_,worlds=ranges_for(state,'broad',case['seed']);normal=river_values(worlds,state.actor,'price_rank',guard=guard)
        for mapping in maps:
            moved=[]
            for w in worlds:
                s=w['state'].clone();s.holes=[[c//4*4+mapping[c%4] for c in pair] for pair in s.holes];s.fullboard=[c//4*4+mapping[c%4] for c in s.fullboard];moved.append({'state':s,'weight':w['weight']})
            other=river_values(moved,state.actor,'price_rank',guard=guard);error=max(abs(normal[k]-other[k]) for k in normal)
            assert error<1e-8;reference_checks.append({'case_id':case['id'],'maximum_reference_ev_change_bb':error})
    return {'models':results,'reference_equivalence_checks':reference_checks,'limits':'Global suit relabeling conjugates board, Hero, joint ranges and suit-invariant declared opponents. Historical neural opponents may be suit-asymmetric, so sensitivity alone is not proof of representation root cause. Locked terminal payoff is invariant independent of opponents. Non-equivalent edits change blocker/suit relations and need not preserve actions.'}


def analyze():
    from verification.action_oracle.experiment import OUT,PUB,ROOT,OLD,State,read,lines,write,write_lines,run,guard,sha
    start=time.perf_counter();guard();protocol=read(PUB/'protocol.json');cases=lines(OUT/'cases.jsonl');snapshots=lines(OUT/'snapshots.jsonl')
    infer=read(OUT/'model-inference.json');references=lines(OUT/'action-references.jsonl');lookup={c['id']:(i,c,s) for i,(c,s) in enumerate(zip(cases,snapshots))}
    assert len(references)==60*9,('Incomplete frozen references',len(references))
    rows=[]
    for ref in references:
        index,case,snap=lookup[ref['case_id']]
        for model in infer:rows.append(_enrich(ref,model['outputs'][index],case,snap,model['seed'],model['stage']))
    if (OUT/'conditional-ranking-rows.jsonl').exists():assert lines(OUT/'conditional-ranking-rows.jsonl')==rows
    else:write_lines(OUT/'conditional-ranking-rows.jsonl',rows)
    groups={}
    for model in infer:
        selected=[r for r in rows if r['seed']==model['seed'] and r['stage']==model['stage']]
        key=f"{model['seed']}-{model['stage']}"
        groups[key]={}
        for label,predicate in [('river100',lambda r:r['street']==3 and r['depth_bb']==100),('off_depth',lambda r:r['kind']=='off_depth'),('postflop_fixed_continuation',lambda r:r['street'] in (1,2))]:
            rr=[r for r in selected if predicate(r)];groups[key][label]=_aggregate(rr)
        for field in ['street','players','depth_bb','spr_bucket','actor_position']:
            groups[key]['by_'+field]={str(value):_aggregate([r for r in selected if r[field]==value]) for value in sorted({r[field] for r in selected})}
        good=[r for r in selected if r['top1_correct']]
        groups[key]['average_retention_when_q_near_best']={'conditional_rows':len(good),'average_mass_on_near_best':_mean([r['average_mass_on_near_best'] for r in good]),'average_root_loss_bb':_mean([r['average_root_opportunity_loss_bb'] for r in good])}
    locked=read(OUT/'locked-calibration.json');exact_calibration=[]
    for model in locked['model_outputs']:
        rr=[]
        for case,snap,truth,pred in zip(locked['cases'],locked['snapshots'],locked['exact_action_values_bb'],model['outputs']):
            values=truth|{key:truth[str(snap[key+'_action']['id'])] for key in ['teacher','student']}
            row=_enrich({'means':values},pred,case,snap,model['seed'],model['stage']);row['target_alignment']='EXACT target-aligned terminal full-hand net';rr.append(row)
        exact_calibration.append({'seed':model['seed'],'stage':model['stage'],'all_locked':_aggregate(rr),
                      'by_family':{kind:_aggregate([r for r in rr if r['kind']==kind]) for kind in ['locked_tie','locked_nuts']},'rows':rr})
    # Integer known Fold tests on all generated ordinary legal roots plus side pots.
    sidecases=lines(OUT/'side-fold-cases.jsonl');sidesnaps=lines(OUT/'side-fold-snapshots.jsonl');side_models=[]
    for model in protocol['models']:
        stem=f"side-fold-native-{model['seed']}-{model['stage']}"
        if not (OUT/(stem+'.stdout.txt')).exists():run([OLD,'zoom8-neural','infer','--checkpoint',model['path'],'--observation',OUT/'side-fold-observations.jsonl'],stem,30)
        side_models.append(lines(OUT/(stem+'.stdout.txt')))
    fold=[]
    for model,extra in zip(infer,side_models):
        rr=[]
        for case,pred in zip(cases+sidecases,model['outputs']+extra):
            s=State.replay(case)
            if not any(a['id']==0 for a in s.menu()):continue
            assert s.total[s.actor]<=max(s.total[i] for i in range(8) if i!=s.actor),'unmatched refund would require a different Fold reference'
            truth=-s.total[s.actor]/200;value=pred['q'][0]*100
            rr.append({'case_id':case['id'],'street':s.street,'players':len(s.live),'depth_bb':s.initial[s.actor]/200,'reference_bb':truth,'predicted_bb':value,'error_bb':value-truth})
        fold.append({'seed':model['seed'],'stage':model['stage'],'count':len(rr),'mae_bb':_mean([abs(r['error_bb']) for r in rr]),'bias_bb':_mean([r['error_bb'] for r in rr]),'rows':rr})
    sensitivity=[]
    for case_id in sorted({r['case_id'] for r in references}):
        refs=[r for r in references if r['case_id']==case_id];ids=[str(a['id']) for a in refs[0]['root_actions']]
        near=[{i for i in ids if r['means'][i]>=max(r['means'][j] for j in ids)-.05} for r in refs]
        flips=[]
        for a,b in itertools.combinations(ids,2):
            changes=[]
            for r in refs:
                delta=r['means'][a]-r['means'][b]
                if r.get('paired_terminal_bb'):
                    ci=paired_interval([x-y for x,y in zip(r['paired_terminal_bb'][a],r['paired_terminal_bb'][b])])
                    if ci['lower95']<=0<=ci['upper95']:continue
                changes.append(delta)
            if not changes:continue
            if min(changes)<-.25 and max(changes)>.25:flips.append([a,b])
        exact=all(r['exact_conditional'] for r in refs)
        sensitivity.append({'case_id':case_id,'exact_conditional':exact,'top1_model_sensitive':not bool(set.intersection(*near)) if exact else None,
                            'point_estimate_top1_sensitive':not bool(set.intersection(*near)),'ranking_model_sensitive':bool(flips),'reversing_pairs':flips,
                            'note':'Postflop rank reversals require paired confidence bounds away from zero; point-estimate top1 differences alone are inconclusive'})
    if (OUT/'suit-equivalence.json').exists():suit=read(OUT/'suit-equivalence.json')
    else:
        suit=_suit_report(cases,locked['cases'],protocol)
        write(OUT/'suit-equivalence.json',suit)
    summary={'format':'poker-action-value-oracle-v1-results','diagnostic_only':True,'public_states':len(cases),'separate_locked_exact_states':len(locked['cases']),'separate_sidepot_fold_states':len(sidecases),
        'conditional_reference_rows':len(references),'conditional_metrics_rows':len(rows),'models':groups,'exact_locked_calibration':exact_calibration,'known_integer_fold':fold,
        'model_sensitivity':sensitivity,'buffer_audit':read(OUT/'training-semantics-audit.json'),
        'mathematics':read(OUT/'mathematics-and-bridge.json'),'additional_mathematics':read(OUT/'math-audit-summary.json'),
        'metric_limits':{'conditional_MAE':'Hypothetical-environment discrepancy; NOT absolute trained-Q error','locked_MAE':'Exact target-aligned full-hand net return, in BB','average':'No value MAE: probabilities are not values; expected root value/regret under reference continuation is measured instead','teacher_student':'No independent value predictions exposed; actions evaluated exactly, off-neural-menu actions retained','postflop':'Fixed check/call Hero continuation; no BR numerical truth; uncertain MC action pairs excluded. Top1 and opportunity loss are descriptive plug-in maxima and have selection bias.','sampling':'Average over declared synthetic fixtures/conditions, not a target-player distribution, whole-hand BB/100 or blind promotion'},
        'analysis_wall_seconds':time.perf_counter()-start,'finished_utc':datetime.now(timezone.utc).isoformat()}
    # Source clocks/timestamps retained separately; no old formal criteria altered.
    write(OUT/'summary.json',summary)
    print(json.dumps({'completed_conditional_rows':len(references),'exact_locked_states':len(locked['cases']),'sidepot_fold_states':len(sidecases),'analysis_seconds':summary['analysis_wall_seconds']}),flush=True)


from datetime import datetime,timezone


def feature_checks():
    """Exploratory fixed-input readout only; reuses every existing reference EV."""
    from verification.action_oracle.experiment import OUT,PUB,OLD,read,lines,write,write_lines,run,guard,sha
    guard();protocol=read(PUB/'protocol.json');cases=lines(OUT/'cases.jsonl');locked=read(OUT/'locked-calibration.json')
    snapshots=lines(OUT/'snapshots.jsonl')+locked['snapshots'];inputs=[]
    for snapshot in snapshots:
        obs=snapshot['observation']
        inputs.append(dict(obs,cards=[0.]*208))
        g=list(obs['global']);g[19]=0.
        inputs.append(dict(obs,history=[],**{'global':g}))
    write_lines(OUT/'feature-channel-inputs.jsonl',inputs)
    write(PUB/'feature-channel-design.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Static exploratory channel intervention; no new trajectories or policy changes',
        'input_sha256':sha(OUT/'feature-channel-inputs.jsonl'),'states':len(snapshots),'channels':['cards_zero','history_zero'],
        'reference':'Reuse existing exact locked targets and conditional100BB river BR values','limits':'Zeroed channels can be outside training support; effects do not prove general useful understanding or authorize dropping input channels'})
    normal=read(OUT/'model-inference.json');refs=lines(OUT/'action-references.jsonl');lookup={c['id']:i for i,c in enumerate(cases)}
    def recommendation(pred,means):
        p=dict(pred['avg_probabilities']);chosen=max(p,key=lambda a:pred['q'][a])
        return means[str(chosen)],sum(p[a]*means[str(a)] for a in p)
    result=[]
    for model,base,lockedbase in zip(protocol['models'],normal,locked['model_outputs']):
        assert (model['seed'],model['stage'])==(base['seed'],base['stage'])==(lockedbase['seed'],lockedbase['stage'])
        stem=f"features-{model['seed']}-{model['stage']}"
        run([OLD,'zoom8-neural','infer','--checkpoint',model['path'],'--observation',OUT/'feature-channel-inputs.jsonl'],stem,45)
        predicted=lines(OUT/(stem+'.stdout.txt'));assert len(predicted)==len(inputs)
        per={}
        for channel,label in enumerate(['cards_zero','history_zero']):
            exact=[];conditional=[]
            for i,truth in enumerate(locked['exact_action_values_bb']):
                before=recommendation(lockedbase['outputs'][i],truth);after=recommendation(predicted[(len(cases)+i)*2+channel],truth)
                exact.append([before[0]-after[0],before[1]-after[1]])
            for r in refs:
                index=lookup[r['case_id']]
                if r['metadata']['street']!=3 or r['metadata']['depth_bb']!=100:continue
                before=recommendation(base['outputs'][index],r['means']);after=recommendation(predicted[index*2+channel],r['means'])
                conditional.append([before[0]-after[0],before[1]-after[1]])
            per[label]={'locked_states':12,'locked_q_normal_minus_masked_ev_bb':_mean([x[0] for x in exact]),'locked_average_normal_minus_masked_ev_bb':_mean([x[1] for x in exact]),
                        'river100_public_states':42,'river100_conditional_rows':len(conditional),'river100_q_normal_minus_masked_ev_bb':_mean([x[0] for x in conditional]),'river100_average_normal_minus_masked_ev_bb':_mean([x[1] for x in conditional])}
        result.append({'seed':model['seed'],'stage':model['stage'],'channels':per})
    write(OUT/'feature-channel-diagnostics.json',{'models':result,'sign':'Positive normal-minus-masked EV means normal input helps on this fixture/reference; negative means masking improves it',
        'scope':'No new simulations, training or weights; no population-confidence inference. Locked targets are exact; conditional river references have historical-training target mismatch.'})
    print(json.dumps({'feature_readout_states':len(snapshots),'models':len(result),'new_simulation_trajectories':0}))


if __name__=='__main__':analyze()
