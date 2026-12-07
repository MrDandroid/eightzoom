"""Score complete paid-after-rake hands with the independent deal as the paired observation."""
import math
import numpy as np

SEEDS = (11, 22, 33)
Z = 1.959963984540054


def interval(x):
    center=float(np.mean(x))
    half=Z*float(np.std(x,ddof=1))/math.sqrt(len(x))
    return {"point":center,"ci95":[center-half,center+half]}


def levels(x):
    a,b,h=x.T
    return {k:interval(arr) for k,arr in (
        ("A",a),("B",b),("H",h),("B-A",b-a),("B-H",b-h),("H-A",h-a))}


def count_tail(hist, lo):
    """Exact expected shortfall of 10% mass even with ties & noninteger boundary."""
    total=int(hist.sum())
    q=int(np.searchsorted(hist.cumsum(),(total+9)//10))+lo
    ticks=np.arange(lo,lo+len(hist))
    direct=q+10*float(np.dot(np.minimum(ticks-q,0),hist))/total
    return q,direct


def score(path, clusters):
    led=np.memmap(path,mode='r',dtype='<i4',shape=(clusters,3,2,8,3,2))
    lo=int(led[...,0].min())
    hi=int(led[...,0].max())
    assert lo>=-60000 and hi<=420000 and led[...,1].min()>=0 and led[...,1].max()<=1000
    means=np.empty((clusters,3,2,3),dtype=float)
    hist=np.empty((3,2,3,hi-lo+1),dtype=np.int64)
    for s in range(3):
        for l in range(2):
            pay=led[:,s,l,:,:,0]
            means[:,s,l,:]=pay.mean(axis=1)
            for a in range(3):
                hist[s,l,a]=np.bincount((pay[:,:,a]-lo).ravel(),minlength=hi-lo+1)
    def group(cells):
        net=sum(means[:,s,l,:] for s,l in cells)/len(cells)*.5
        h=sum(hist[s,l] for s,l in cells)
        assert np.all(h.sum(axis=1)==clusters*8*len(cells))
        q,exact=map(np.asarray,zip(*(count_tail(row,lo) for row in h)))
        influence=np.zeros((clusters,3))
        for s,l in cells:
            pay=led[:,s,l,:,:,0]
            influence+=np.minimum(pay-q,0).mean(axis=1)
        influence=(q+10*influence/len(cells))/200
        assert np.allclose(influence.mean(axis=0),exact/200,atol=1e-8,rtol=0)
        return {"net_bb100":levels(net),"tail_bb_hand":levels(influence),
                "decile_cutoff_ticks_A_B_H":q.tolist(),"hands_per_arm":clusters*8*len(cells)}
    groups={"pooled":[(s,l) for s in range(3) for l in range(2)]}
    for s,seed in enumerate(SEEDS):
        groups[str(seed)]=[(s,0),(s,1)]
        for l in range(2):
            groups[f"{seed}:orientation_{l}"]=[(s,l)]
    for l in range(2):
        groups[f"orientation_{l}"]=[(s,l) for s in range(3)]
    return {key:group(cells) for key,cells in groups.items()}


def gates(groups):
    p=groups["pooled"];tail=p["tail_bb_hand"]["B-A"]["ci95"]; ids=("B-A","B-H")
    mean=p["net_bb100"]
    requirements={
        "pooled_overall_practical_and_reliable":mean["B-A"]["point"]>=3 and mean["B-A"]["ci95"][0]>0,
        "pooled_joint_hit_practical_and_reliable":mean["B-H"]["point"]>=3 and mean["B-H"]["ci95"][0]>0,
        "replicates_all_three_seeds":all(groups[str(s)]["net_bb100"][k]["point"]>0 for s in SEEDS for k in ids),
        "pooled_tail_protected":tail[0]>-2 and tail[1]>=0,
        "individual_tail_protected":all(groups[str(s)]["tail_bb_hand"]["B-A"]["ci95"][1]>=-2 for s in SEEDS)}
    excluded=any(mean[k]["ci95"][1]<3 for k in ids)
    confirmed_harm=tail[1]<0 or not requirements["individual_tail_protected"]
    status=("PASS" if all(requirements.values()) else "FAIL" if excluded or confirmed_harm else "INCONCLUSIVE")
    return status,requirements


def report(verdict):
    p=verdict["groups"]["pooled"]
    def show(v):
        a,b=v['ci95'];return f"{v['point']:+.2f} [{a:+.2f}, {b:+.2f}]"
    whole=p["net_bb100"]["B-A"]; both=p["net_bb100"]["B-H"]; risk=p["tail_bb_hand"]["B-A"]
    if both["ci95"][0]>0:
        joint="已有打法有可重复的总体收益改善。" if verdict["requirements"]["replicates_all_three_seeds"] else "已有打法的总体收益提高，三个种子的两项收益未全部同向。"
    elif both["ci95"][1]<0:joint="已有打法的总体收益下降。"
    else:joint="已有打法的收益变化尚无定论。"
    paid="值得进行一次事先限定成本和迭代数的付费验证。" if verdict["status"]=="PASS" else "未通过冻结的付费门槛，建议先不租服务器。"
    lines=[f"验收结论　{verdict['status']}。{joint}{paid}",
        f"整手扣抽水收益变化（3 亿次减 1.5 亿次）　{show(whole)} BB/100",
        f"只在两版都查到有效打法时换为新版　{show(both)} BB/100",
        f"最差 10% 平均每手净收益　{p['tail_bb_hand']['A']['point']:.2f} → {p['tail_bb_hand']['B']['point']:.2f} BB，变化 {show(risk)} BB/手",
        f"整手净收益水平　{p['net_bb100']['A']['point']:.2f} → {p['net_bb100']['B']['point']:.2f} BB/100","",
        "种子　　　　　整手变化 BB/100　　　已有打法变化 BB/100　　　最差10%变化 BB/手"]
    for s in SEEDS:
        g=verdict['groups'][str(s)]
        lines.append(f"{s}　　{show(g['net_bb100']['B-A'])}　　{show(g['net_bb100']['B-H'])}　　{show(g['tail_bb_hand']['B-A'])}")
    lines.extend(["",f"{verdict['clusters']:,} 个独立牌序簇，{verdict['hands']:,} 手。括号为按独立牌序配对的 95% 区间。","三个种子均只打另外两个种子的 1.5 亿次冻结模型。结果用于研发决策，真人牌力需独立验证。"])
    return "\n".join(lines)+"\n"

