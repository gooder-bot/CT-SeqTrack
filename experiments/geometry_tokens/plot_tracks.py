"""八轨迹全部预测帧。绘图直接使用闭环发布框三维中心误差。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    colors = ['#404040','#0072B2','#C55200','#00805B','#93599B']
    dashes = ['dotted','solid','dashed','dashdot',(0,(5,1,1,1,1,1))]
    names = ['A0 · E58','A1 · continued','A2 · shared','A3 · spatial','A4 · both']
    sources, data = {}, {}
    for i in range(5):
        folder = args.root/'eval'/('800' if i else '')/f'A{i}'
        source = folder/'closed_frames.csv'
        sources[str(source.relative_to(args.root))] = hashlib.sha256(source.read_bytes()).hexdigest()
        with source.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 833
        data[i] = {}
        for r in rows:
            data[i].setdefault(r['track'],[]).append((int(r['step']),float(r['final_error_m'])))
    fig, axes = plt.subplots(4,2,figsize=(10,10),sharey=True)
    for ax, track in zip(axes.flat, sorted(data[0])):
        for i in range(5):
            x,y = zip(*data[i][track])
            assert x == tuple(range(1,len(x)+1))
            ax.plot(x,y,color=colors[i],ls=dashes[i],lw=1.25,alpha=.85,label=names[i])
        ax.set_yscale('symlog',linthresh=1)
        ax.set_title(track,loc='left',fontsize=11,weight='bold')
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5,integer=True))
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=9)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.53,.941))
    fig.suptitle('Closed-loop error on the eight screening tracks',x=.07,y=.977,ha='left',fontsize=17)
    fig.text(.071,.946,'KITTI Car   /   800 updates   /   training seed 42   /   833 predictions',fontsize=10)
    fig.supylabel('Final 3D center error (m) · linear to 1 m, logarithmic above',fontsize=10,x=.014)
    fig.supxlabel('Prediction step since legal initialization',fontsize=10,y=.028)
    fig.subplots_adjust(top=.872,bottom=.078,left=.08,right=.98,wspace=.10,hspace=.48)
    if args.out.exists():
        raise FileExistsError(args.out)
    fig.savefig(args.out,dpi=155,facecolor='white')
    plt.close(fig)
    with args.out.with_suffix('.json').open('x') as f:
        json.dump(dict(sources=sources,matplotlib=matplotlib.__version__,metric='final_error_m',
                       smoothing=False,frames_excluded='initialization only',scale='symlog, linthresh=1'),f,indent=2)


if __name__ == '__main__':
    main()
