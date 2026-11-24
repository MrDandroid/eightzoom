"""Publish one compact audit report; large complete replay logs remain intact locally."""
from datetime import datetime,timezone
import csv,gzip,json,shutil,subprocess
from pathlib import Path
from .run import OUT,PUBLISH,save
from .inventory import sha

def main():
    PUBLISH.mkdir(parents=True,exist_ok=True)
    inv=json.loads((OUT/'checkpoint-inventory.json').read_text());att=json.loads((OUT/'attribution.json').read_text());proof=json.loads((OUT/'replay-proof.json').read_text())
    for name in ('checkpoint-inventory.json','attribution.json','replay-proof.json','input-freeze.json','record-location-check.json','first-divergence-examples.json','state-traces.jsonl.gz','record-locations.jsonl.gz','source-evidence.json'):
        shutil.copyfile(OUT/name,PUBLISH/name)
    for name in ('authentic-training-root-witnesses.jsonl','common-probe21-probability-checked.jsonl'):
        with (OUT/name).open('rb')as f,gzip.open(PUBLISH/(name+'.gz'),'wb',compresslevel=6)as g:shutil.copyfileobj(f,g)
    metadata={}
    for p in OUT.glob('*.log'):
        if p.stat().st_size<1_000_000:metadata[p.name]=p.read_text(errors='replace')
    for p in OUT.glob('*.result.json'):metadata[p.name]=json.loads(p.read_text())
    save(PUBLISH/'execution-metadata.json',metadata)
    bins=PUBLISH/'bin';bins.mkdir(exist_ok=True)
    for name in ('sharingan-pipeline-audit.exe','root_witness.exe','probe_matrix.exe'):
        shutil.copyfile(Path('experiments/generated/sharingan-training-v1/target/release')/name,bins/name)
    local=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file():local.append(dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)))
    save(PUBLISH/'local-raw-files.json',dict(files=local,large_raw_reason='Full per-hand decision log retained locally, not duplicated into Git; reproduce from frozen checkpoint inputs with the provided read-only binary.'))
    sources=[]
    for p in sorted(Path('verification/sharingan_pipeline_audit').rglob('*')):
        if p.is_file()and '__pycache__'not in p.parts:sources.append(dict(path=str(p),sha256=sha(p)))
    save(PUBLISH/'audit-source-sha256.json',sources)
    with (PUBLISH/'all21-checkpoints.csv').open('w',newline='',encoding='utf-8')as f:
        keys=['seed','iterations','infosets','preflop_infosets','postflop_infosets','phi_positive_infosets','phi_mass','snapshot_count','post_snapshot_positive_infosets','current_regret_substitute_infosets','repeated_infoset_query_fraction','mean_export_entropy_nats']
        w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows({k:r[k]for k in keys}for r in inv['checkpoints'])
    with (PUBLISH/'coverage-by-source-street.csv').open('w',newline='',encoding='utf-8')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['seed','iterations','source','street','decisions','average_hit','average_empty','fallback','missing','zero_action'])
        for r in att['by_source_street']:
            c=r['counts'];w.writerow([r['seed'],r['stage'],r['field'],r['street'],c['decisions'],c.get('BLUEPRINT_HIT',0),c.get('AVERAGE_POLICY_EMPTY',0),c.get('HEURISTIC_FALLBACK',0),c.get('KEY_MISSING',0),c.get('BLUEPRINT_ZERO_ACTION',0)])
    policy=[]
    for m in att['policy_totals']:
        if m['policy'].endswith('it16')or m['policy'].endswith('it20000'):
            n=m['decisions'];policy.append(f"| {m['policy']} | {100*m['average_hits']/n:.3f}% | {100*m['average_empty']/n:.3f}% | {100*(m['missing']+m['desync_fallback']+m['shape_errors'])/n:.3f}% |")
    counts=[]
    for r in inv['checkpoints']:
        counts.append(f"| {r['seed']} | {r['iterations']:,} | {r['infosets']:,} | {r['phi_positive_infosets']:,} | {r['phi_mass']:,} | {r['snapshot_count']} | {r['post_snapshot_positive_infosets']:,} | {r['current_regret_substitute_infosets']:,} |")
    bystreet=[]
    for seed in (11,22,33):
        for st,label in enumerate(('Preflop','Flop','Turn','River')):
            rows=[r for r in att['by_source_street']if r['seed']==seed and r['stage']==20000 and r['street']==st];n=sum(r['counts']['decisions']for r in rows)
            av=sum(r['counts'].get('BLUEPRINT_HIT',0)for r in rows);em=sum(r['counts'].get('AVERAGE_POLICY_EMPTY',0)for r in rows);fb=sum(r['counts'].get('HEURISTIC_FALLBACK',0)for r in rows)
            bystreet.append(f'| {seed} | {label} | {n:,} | {100*av/n:.3f}% | {100*em/n:.3f}% | {100*fb/n:.3f}% |')
    attribution=[]
    for seed in (11,22,33):
        rr=[x for x in att['first_divergence_accounting']if x['seed']==seed]
        contribution=lambda kind:sum(x['contribution_to_whole_mixture_bb100']for x in rr if x['first_divergence']==kind)
        attribution.append(f"| {seed} | {contribution('HEURISTIC_FALLBACK -> CURRENT_REGRET_SUBSTITUTE'):+.2f} | {sum(x['contribution_to_whole_mixture_bb100']for x in rr):+.2f} |")
    total=sum(x['infosets']for x in inv['checkpoints']);proofs=sum(x['full_state_key_proofs']for x in att['policy_totals'])
    report=f'''# Training-to-Inference Pipeline Audit V1

现有检查点、累计文件和同牌序重放在已验证范围内一致，未发现系统性导出或接线错误；但平均累计为空时，导出的实际是当前遗憾匹配策略，不能把全部表命中称为平均策略。
观察到的总体退步主要集中在“早期启发式回退→后期翻前当前遗憾策略”的首次动作分歧牌局；这只是同牌序收益分区，尚不能区分训练不足、平均累计稀疏与抽象/学习质量的独立因果作用。
目前没有证据批准继续扩大训练或租赁服务器；选择 **B（已验证链路未见系统性接线错误，但策略学习不足）**，停止扩大当前短训练方案，不启动下一轮诊断。

## 固定范围与不可冒充的证据

基线提交b3f07c5e905ddfc9e7c7277d849e8aee622509c8；上游6a11d9b4e44e4819ed5eacb53552118ed1374f1b。继续使用原实验分支，无新分支、训练、模型下载、API费用、服务器租赁或正式策略修改。

全部21个原始检查点、final.bin、snapshots.sum及元数据都保留。input-freeze.json逐文件给出原始SHA256，最终verify命令重新读取核验。原训练器/评估器源码未改；新增程序只读包装原始BlueprintPolicy。原收益/最后街道/行动数结果文件与本轮重放文件SHA256完全一致：`{proof['sha256']}`。原完整动作序列未存档，不能声称逐动作与原存档独立核对；本轮每个记录动作与新重放历史逐条核对。原生策略与RNG流程保持不变。这是原16,384簇/3,833,856手的重放，不是新的独立验收或功效扩充。

**历史证据边界：** 原程序没有记录每次训练访问的原始状态、逐信息集访问计数、逐座位遗憾更新计数。PLBP4只保存合并键、形状和槽位，不能从哈希无损恢复所有历史。不能交付不存在的完整翻后原始训练轨迹。我们实际恢复了6,960条“检查点×原始迭代”的遍历者0根状态见证（部分迭代在多个检查点重复，不是6,960个独立信息集）；利用当时固定seed/iteration派生RNG及sample_ctx顺序，跳过存在前置UPDATE-STRATEGY的t=10,000，无新增遍历。

其余完整状态追踪来自同一冻结评估的真实合法状态，经原公开历史重建训练端抽象状态，明确不是原始翻后训练日志。结论B针对可验证链路，不是对未记录的所有历史逐次更新的全面证明；唯一学习根因仍无法区分。

## 训练日程与平均累计

源代码依据（固定上游本地副本，文件哈希另存）：

- `sharingan-1/pluribus/src/lib.rs::scaled_schedule`：per_min=max(total/11520,1)。本轮全部阶段16～20,000的per_min=1。
- `blueprint/src/trainer.rs::Schedule::paper`：discount_interval=10、lcfr_until=400、prune_after=200、strategy_interval=10000、avg_after=800；这是上游CLI按总迭代缩放后的实验日程，不能称为已跑完原论文的墙钟训练日程。
- `Trainer::iteration`在[0,to)循环。满足t%10000=0且t>=800的只有t=10000，所以20,000检查点只有一个累计时点，六个座位各调用一次UPDATE-STRATEGY；不是遗漏了t=20000。
- `Trainer::run`在预热后按4,096迭代批次回调。CLI虽设置snap_every=200，但只在回调时检查，不会补做批次内部全部200间隔快照。实际4496/8592/12688/16784/20000折叠5次，与原始stderr和PLSA1头一致。
- `Store::average`：phi质量>0才用phi，否则回退Store::strategy。`snapshot::export_in_place`：翻后有非零snapshot sums才用快照平均，否则调用average，最终将概率×1e6写入遗憾槽并清空导出副本phi。原始训练状态未变。
- 实际评估的ModelSource对final.bin调用strategy，读取已导出概率，不再错误二次累计。

因此“一次翻前更新、五次快照”符合此次配置和上游执行方式，本身不是需要修复的偏离上游错误。当前小训练计划的累计显然稀疏；不能由此推断增加次数必然改善收益。

每个种子各座位作为遍历者的次数=该检查点迭代数，是源码循环与正常完成记录推导；不是新增逐座位测量。遗憾更新调用次数不能从最终正负值倒推，JSON中明确为null。

| 种子 | 迭代 | 信息集 | 非零phi信息集 | phi质量 | 快照数 | 非零翻后快照信息集 | 无平均累计、用当前遗憾 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(counts)}

正/负/零遗憾槽位、数值极值、质量、导出概率熵、快照覆盖次数分布及逐阶段数据见checkpoint-inventory.json。snapshot质量单位是sum(round(255*p))，不是访问数或统计有效样本量；各信息集因分配时间不同只被1～5次快照覆盖，不能一律记作五次。

全人口Flop/Turn/River的拆分无法从PLBP4单独恢复（只有with_avg可区分翻前/翻后，没有街道字段或可逆历史）；以下各街统计来自可重放决策，不能冒充全部训练键的街道人口统计。

## 训练—导出—推理一致性

1. 全部21份文件共 **{total:,}条检查点信息集记录**，逐条比较原始/导出键、形状、槽位与独立NumPy公式，概率舍入误差符合1e6导出精度。没有仅抽查少量记录后声称全量通过。
2. 6,960条真实训练根状态见证，原始记录/导出记录/native策略全部一致；均为翻前根，不冒充四街原始训练访问。
3. 固定重放记录 **{att['logged_hero_decisions']:,}次Hero决策**，其中 **{proofs:,}次同步查询**重建了完整抽象动作索引路径、各步合法菜单及State，比较Trainer HistKey与推理Shadow的完整状态/桶/动作顺序/输出概率，不是只比较哈希。离树历史按上游Shadow翻译，实际桌面State与抽象State不同本身不是错误。
4. 658个共同已有状态探针×21检查点=13,818次原生查询。逐一重建真实公开历史和抽象路径，3,246次命中概率/映射一致，缺失键也与完整原始/导出索引一致。该探针是诊断配额样本，不用它估计流量命中率。
5. record-locations.jsonl.gz额外独立实现键混合函数，定位20,778条根状态/共同探针引用；给出原始和导出索引记录的文件字节位置、概率区域字节位置和完整索引查询结果。不是把arena槽偏移冒充文件字节偏移。

结果：已累计但未导出=0；已导出但原生推理错误找不到=0（上述完整索引和执行查询范围）；动作数不匹配=0；概率异常=0；键重建错误=0。原始训练表中没有该键，和导出遗漏，是不同事件。

## 真实动作来源

A BLUEPRINT_HIT仅指有效phi或snapshot平均权重命中。B BLUEPRINT_ZERO_ACTION为正交标记，表示存在键且至少一个动作概率为零，可与A或C重叠，不能与KEY_MISSING混淆。C AVERAGE_POLICY_EMPTY表示有键但平均质量为0，上游使用当前遗憾匹配（正遗憾也为空时均匀）；D KEY_MISSING表示完整原始和导出索引均无键；E INFERENCE_ERROR只表示异常解码/查询/形状问题，本轮0；F HEURISTIC_FALLBACK是输出来源，原因另记D或UNREPRESENTABLE_HISTORY。

UNREPRESENTABLE_HISTORY是上游Shadow无法保持行动结构同步的明确状态，本轮34,467次；不将这种已知离树回退统称解码错误。默认keep_sync=true下，D/失同步路径都调用上游fallback_action的400次权益抽样，不是Teacher或随机补牌策略。

全重放合计：A=7,036；C=1,638,232；D=4,886,880；失同步=34,467；总计6,566,615次。B计数及当前遗憾均匀/非均匀子类见attribution.json。

| 策略 | 真实平均命中 | 平均为空、当前遗憾 | 启发式回退 |
|---|---:|---:|---:|
{chr(10).join(policy)}

以下为后期20,000检查点，各街分母为该街全部Hero决策：

| 种子 | 街道 | 决策数 | 平均命中 | 当前遗憾替代 | 启发式回退 |
|---|---|---:|---:|---:|---:|
{chr(10).join(bystreet)}

后期平均为空替代全部发生在翻前；后期翻后已存表键都有最后快照覆盖，但推理时极少能找到这些键。早期Flop/Turn/River平均累计为零。全部四阶段、每来源/每街计数和比例见coverage-by-source-street.csv，不能用总体命中率掩盖翻后覆盖。

## 收益归因：只作观察性分区

3,538,944手被测训练策略牌局逐手保存Hero可见状态引用、公开完整历史、每次查询的平均权重/原始遗憾/概率/实际动作/原因及终局收益。另294,912手固定弃牌对照在原始完整结果中保留。每次决策history_index可重建当时状态；完整公共牌仅在牌局结束后的board_after_finish_only字段提供，不进入策略输入。没有进行替换回退的反事实对战。

对每对早期/后期同牌序、同座位、同来源牌局，寻找第一次不同公开动作，验证此前公开历史、Hero底牌和可见公共牌相同；两边首次不同动作均属于Hero。按该动作的来源变化分区，分区中的整手实际收益差加总严格恢复原总体差。**这是记账分区，不是该模块独立造成的因果贡献**，后续行动和到达状态仍由策略共同决定。

| 种子 | 回退→当前遗憾分区，对全体BB/100差的记账项 | 全体后期−早期BB/100 |
|---|---:|---:|
{chr(10).join(attribution)}

主要负项的首次改变动作均为翻前。旧启发式被新训练表中的当前遗憾策略替换，是退步发生位置的强证据；不能把这些牌局全部损失归为“平均策略失败”，也不能据此证明改变平均频率就能修好。

按TABLE_ONLY/FALLBACK_ONLY/MIXED/NO_HERO_DECISION分组的实际手数与收益见hand_cohorts；这些分组受策略影响，均为描述统计，不能当独立模块EV。按来源的首次分歧分区、实际收益和按牌序簇计算的记账区间全部保留。

旧结果来源异质性不变：TAG/LAG后期−早期约−301/−326/−326BB/100；Rank/Price约+8/+8/+12；Categorical约+24/+24/+27。未调整来源权重，合成结果不代表真人盈利。

## 规模充分性与最终决定

现有阶段没有精确5,000/10,000检查点。使用4,496（22.48%）、8,592（42.96%）、12,688（63.44%）及后期真实值，不插值冒充25%/50%测量。

三个种子信息集持续增长，累计遍历槽位访问中的重复比例从约1%升到约35%（这是全部遍历的总节点数减独立已建键的聚合比例；不是逐街/逐信息集访问日志）。平均权重只在规定时点增长；三种子无权重导出占比到后期仍约66%～68%，主要为翻前。全记录平均熵约0.91→0.71nats，菜单/状态人口会改变，不能单凭熵下降证明学习良好。翻后真实覆盖增长很小，收益整体持续变差。

**最终决定B：** 已验证的累计、导出、键与原生查询链路一致，没有找到适合执行“一个最小修复”的明确实现错误，本轮策略修改次数=0。当前覆盖与平均证据不足，现有学习曲线不支持扩大当前训练方案或租服务器。停止当前短训练配置的扩大投入，保留Teacher和全部旧版本，不将本次审计解释为否定整个Sharingan或多人Blueprint方向。

仍不能区分：更充分训练后的质量、平均累计稀疏与抽象/遗憾学习的独立影响、离树对手导致的范围覆盖偏移。缺少的原始翻后逐访问数据不能从现有checkpoint事后补出；要获取需预先加只读日志并另行批准训练。本轮不提出或启动新的诊断项目，不承诺增加训练必然有效，不自动修改抽象或平均频率。

## 资源与复现

预算开始2026-11-24T15:16:52Z，绝对截止17:16:52Z。本轮实际完成时间和累计作业资源见final-verification.json；0次新训练、0GB新权重、0美元API/服务器。全量重放32.92秒，采样峰值RSS约1.65GiB；统计解码和全索引扫描另计，不能把重放时间当全部研发时间。Python全扫描未持续采样RSS，不伪造其严格峰值。

完整逐决策原始日志较大，保留在本机`experiments/generated/sharingan-pipeline-audit-v1/decisions.jsonl.gz`，compressed bytes=945,825,357。local-raw-files.json给出绝对路径、大小和SHA256；Git保留完整聚合、全量检查点统计、状态/位置追踪、原生程序和复现源码，不复制约0.95GB日志进Git。原模型及原始收益均未删除或覆盖。

当前仓库根目录PowerShell，只核验，不训练：

```powershell
$py = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $py -m unittest verification.sharingan_pipeline_audit.test_analysis -v
& $py -m verification.sharingan_pipeline_audit.verify
```

原生同牌序重放（会新建约1GB日志，输出必须使用新路径；不能覆盖现有文件，不会训练）：

```powershell
./experiments/sharingan-pipeline-audit-v1/bin/sharingan-pipeline-audit.exe experiments/generated/sharingan-training-v1 E:/eightzoom-real-v1-20261124/buckets-200 16384 1977031933711 experiments/generated/audit-manual-hands.jsonl experiments/generated/audit-manual-decisions.jsonl.gz experiments/generated/audit-manual-traces.jsonl.gz
```

审计源码可离线构建：`cargo build --release --locked --offline --manifest-path verification/sharingan_pipeline_audit/native/Cargo.toml`。job runner保留本轮绝对截止，不是自动续期的计算服务。原始输入、共享桶表和上游源码路径沿用已交付本机文件。
'''
    (PUBLISH/'README.md').write_bytes(report.encode('utf-8'))
    # Scientific summary: factual action sources and observational accounting, no new estimates.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    xs=[0,1];bottom=np.zeros(2)
    for label,field,color in [('True average','average_hits','#377eb8'),('Empty avg / current regret','average_empty','#ff9b38'),('Heuristic fallback','fallback','#888888')]:
        values=[]
        for suffix in ('it16','it20000'):
            mm=[m for m in att['policy_totals']if m['policy'].endswith(suffix)];den=sum(m['decisions']for m in mm)
            num=sum(m['missing']+m['desync_fallback']+m['shape_errors']if field=='fallback'else m[field]for m in mm);values.append(100*num/den)
        ax[0].bar(xs,values,bottom=bottom,label=label,color=color);bottom+=values
    ax[0].set_xticks(xs,['Early16','Late20000']);ax[0].set_ylabel('% of actual Hero decisions');ax[0].set_ylim(0,100);ax[0].legend(fontsize=8,loc='lower left');ax[0].set_title('What actually produced the actions')
    tags=['Fallback -> current regret','Other changed actions'];vals=[]
    for tag in tags:
        vals.append(sum(r['contribution_to_whole_mixture_bb100']for r in att['first_divergence_accounting']if (r['first_divergence']=='HEURISTIC_FALLBACK -> CURRENT_REGRET_SUBSTITUTE')==(tag==tags[0]))/3)
    ax[1].barh(tags,vals,color=['#d45050','#44a477']);ax[1].axvline(0,color='black',linewidth=.7);ax[1].set_xlabel('BB/100; realized paired-outcome partition');ax[1].set_title('Observed accounting, NOT causal module EV')
    fig.tight_layout();fig.savefig(PUBLISH/'pipeline-attribution.png',dpi=160);plt.close(fig)
    for p in PUBLISH.rglob('*'):
        if p.is_file()and p.suffix in ('.json','.md','.csv'):p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
    files=[dict(path=str(p.relative_to(PUBLISH)),bytes=p.stat().st_size,sha256=sha(p))for p in sorted(PUBLISH.rglob('*'))if p.is_file()and p.name not in ('SHA256.json','final-verification.json')]
    save(PUBLISH/'SHA256.json',files)
    print(json.dumps(dict(published_files=len(files),decision='B',new_training=0)))

if __name__=='__main__':main()
