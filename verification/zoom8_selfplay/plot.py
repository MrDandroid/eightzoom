"""Render measured paired-development learning curves; no forecasts or fitted values."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .score_cross_teacher import model_coordinate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input');parser.add_argument('output')
    args=parser.parse_args()
    data=json.loads(Path(args.input).read_bytes())
    output=Path(args.output);assert not output.exists()
    csv_path=output.with_suffix('.csv');assert not csv_path.exists()
    curves={};rows=[]
    for arm,result in data['policies'].items():
        coordinate=model_coordinate(arm)
        if coordinate:
            mode,iteration,seed=coordinate
            curves.setdefault((mode,seed),[]).append((iteration,result['overall']))
        r=result['overall']
        rows.append(dict(arm=arm,bb100=r['net_bb100'],ci95_low=r['ci95'][0],ci95_high=r['ci95'][1],
            independent_deal_clusters=r['independent_deal_clusters']))
    with csv_path.open('x',newline='',encoding='utf-8')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'white','axes.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharey=True)
    colors={11:'#2463a6',22:'#dc7b2d',33:'#30815d'}
    for ax,mode,title in zip(axes,('policy','average'),('Upstream export: average or current','Accumulated average or uniform')):
        for (m,seed),values in sorted(curves.items()):
            if m!=mode:continue
            values.sort();xs=[x for x,_ in values];ys=[r['net_bb100']for _,r in values]
            errors=[[r['net_bb100']-r['ci95'][0]for _,r in values],
                    [r['ci95'][1]-r['net_bb100']for _,r in values]]
            ax.errorbar(xs,ys,yerr=errors,label=f'Seed {seed}',marker='o',capsize=3,color=colors[seed],lw=1.7)
        for arm,color,style in [('teacher','#333333','-'),('fold_free_check','#777777','--')]:
            r=data['policies'][arm]['overall']
            ax.axhline(r['net_bb100'],color=color,ls=style,lw=1.2,label=arm)
        ax.set_xscale('log');ax.set_xlabel('Training iterations (8 player traversals each)')
        ax.set_title(title,loc='left',fontweight='bold');ax.legend(fontsize=8,loc='best')
    axes[0].set_ylabel('Net original BB / 100 hands, after rake')
    fig.suptitle(f"Eight-seat 200BB self-play | {data['independent_deal_clusters']:,} shared deal clusters",fontweight='bold',y=.98)
    fig.text(.5,.025,'Three fixed synthetic fields; eight Hero positions per deal. Nominal 95% paired-deal intervals.\nDevelopment evidence only; no human-strength claim. Missing rows use explicit uniform legal actions.',ha='center',fontsize=9,color='#555555')
    fig.tight_layout(rect=(0,.09,1,.94));fig.savefig(output,dpi=170);plt.close(fig)
    print(json.dumps(dict(chart=str(output),table=str(csv_path),source=args.input,forecast_values=False)))


if __name__=='__main__':main()
