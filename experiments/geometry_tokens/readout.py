"""把已重新核算的 CSV 转成相同埋点的 Markdown 表格。"""
import argparse
import csv
from pathlib import Path


def table(labels, data):
    line = lambda row: '| ' + ' | '.join(map(str,row)) + ' |'
    return '\n'.join([line(labels),line(['---']*len(labels)),*map(line,data)])


def num(row, key, decimals=2):
    return f'{float(row[key]):.{decimals}f}'


def boxes(r):
    return [num(r,box+'_error_m',3)+' / '+num(r,box+'_iou',4)
            for box in ('coarse','raw_q0','best','final')]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    def read(name):
        with (args.root/name).open(newline='',encoding='utf8') as f:
            return list(csv.DictReader(f))
    scores=read('arm_metrics.csv')
    def selection(scope, mode, predictions, budget):
        result=[r for r in scores if r['scope']==scope and r['mode']==mode and int(r['pred'])==predictions
                and int(r['training_seed'])==42 and (r['arm']=='A0' or int(r['updates'])==budget)]
        return sorted(result,key=lambda r:r['arm'])
    parts=['# 各组实测指标','S/P 均按项目 benchmark_compat 口径，以百分数表示。闭环 S/P 包含合法首帧。中心误差、精确 3D IoU、证据与候选供给的分母只含预测帧。']
    for budget,predictions in [(200,108),(800,833)]:
        closed=selection('eight','closed',833,budget)
        paired=selection('eight','paired',predictions,budget)
        parts += [f'## {budget} 次更新',f'八轨闭环共 833 个预测帧，配对诊断共 {predictions} 个 A0 前态。']
        for name,rows in [('八轨闭环',closed),('固定前态',paired)]:
            parts += [f'### {name}定位','四列框指标依次给出平均中心误差（m）与平均 IoU。最佳槽按最高有效候选 IoU 选取。',
                table(['组','S / P','raw coarse','raw q0','最佳槽','最终输出','有本车点时供给差'],
                      [[r['arm'],num(r,'success')+' / '+num(r,'precision'),*boxes(r),
                        f"{r['bad_supply_frames']}/{r['visible_frames']} ({num(r,'bad_supply_pct')}%)"] for r in rows])]
        parts+=['### 固定前态当前帧证据','FG、max 胜点和 reader 分别给出本车点通过该环节的比例。点到 token 质心的距离按所有有效点平均。top4 表示每帧本车点最多的四个 token 所占的本车点比例。',
             table(['组','本车点数','FG %','max 胜点 %','reader %','FG 且读到 %','有目标 token/可见帧','空 token %','top4 %','质心距 m'],
                   [[r['arm'],r['target_points'],*[num(r,k) for k in ('fg_pct','winner_pct','reader_pct','fg_reader_pct',
                     'target_tokens_per_visible','empty_pct','top4_pct')],num(r,'mean_radius_m',3)] for r in paired])]
    full=selection('full','closed',6304,800)
    parts += ['## 完整 Test，120 轨、6,304 个预测帧','正式 batch 排程，含单首帧轨的 S/P 共 6,424 帧。',
              table(['组','S / P','raw coarse','raw q0','最佳槽','最终输出','供给差 / 可见'],
                    [[r['arm'],num(r,'success')+' / '+num(r,'precision'),*boxes(r),r['bad_supply_frames']+'/'+r['visible_frames']] for r in full])]
    train=read('train_cost.csv')
    parts += ['## 训练与显存','吞吐和显存取各自真实作业。单步分位数按阶段，略去各臂最初十步，包含原有自然轨迹辅助步。并发作业和启动时刻见各臂 config.json、step200.json、step800.json。',
        table(['组','种子','步段','参数','时间 s','主端点/s¹','步/s¹','单步 P50/P95 ms','峰值 allocated MiB¹','reserved MiB¹'],
           [[r['arm'],r['training_seed'],r['stage_start']+'–'+r['updates'],r['parameters'],num(r,'stage_seconds',1),
             num(r,'main_endpoints_s'),num(r,'updates_s'),num(r,'step_p50_ms',1)+' / '+num(r,'step_p95_ms',1),
             num(r,'peak_allocated_mib',1),num(r,'peak_reserved_mib',1)] for r in sorted(train,key=lambda r:(int(r['updates']),r['arm']))]),
             '¹ 截至该步的累计值。A0 仅评估，参数 3,909,200。']
    if (args.root/'latency.csv').is_file():
        rows=read('latency.csv')
        parts+=['## 单帧推理','物理 A40、B=1、FP32 / FA2 QKV BF16。所有组使用同一组前态，操作顺序随机交错。在线范围含热缓存读取、裁剪、H2D、tracker 和状态提交。',
            table(['物理卡','组','范围','样本','P50 ms','P95 ms','额外峰值 MiB'],
                [[r['gpu'],r['arm'],r['scope'],r['n'],num(r,'p50_ms'),num(r,'p95_ms'),
                  num(r,'max_incremental_mib',1)] for r in sorted(rows,key=lambda r:(r['gpu'],r['arm'],r['scope']))])]
    with args.out.open('x',encoding='utf8') as f:
        f.write('\n\n'.join(parts)+'\n')


if __name__=='__main__':
    main()
