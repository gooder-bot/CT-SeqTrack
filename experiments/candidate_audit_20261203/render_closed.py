"""把已完成的同权重完整闭环配对写成中文表。"""
import argparse
import json
from pathlib import Path


def pp(number):
    return f'{number:+.3f}'


def pair(r,key):
    return f"{r['base'][key]}→{r['arm'][key]}"


def render(path):
    runs=[json.loads(f.read_text()) for f in sorted(path.glob('[ek]*.json')) if f.stem.split('_')[-1] in ('n2','fg70','t60')]
    lines=['# 冻结权重的完整 KITTI Car Test 闭环','','每一行独立配对 6,304 个预测步和 120 个给定首框。S/P 包括首框，由原评测的每帧成功、精度曲线积分得到。救/伤以当帧所选框精确 3D IoU 是否越过 0.5 计数。E58/59/60 为同一次训练的相邻权重；K58 为另一配方训练第 58 轮且仍使用 seed42。三种策略分别只改最终计数门至 2、T 门至 0.60、最终支持概率至 0.70。','','## 得分与逐轨贡献','',
           '| 权重/策略 | 原生 S/P | 本臂 S/P | ΔS / ΔP（点） | 救/伤帧 | 影响最大轨 | 去该轨 ΔS / ΔP |',
           '|---|---:|---:|---:|---:|---|---:|']
    for r in runs:
        rem=r['leave_largest']
        lines.append(f"| [{r['run']}]({r['run']}_tracks.csv) | {r['base_s']:.4f}/{r['base_p']:.4f} | {r['arm_s']:.4f}/{r['arm_p']:.4f} | {pp(r['dS'])}/{pp(r['dP'])} | {r['rescue']}/{r['hurt']} | {r['largest_abs_track']} | {pp(rem['dS'])}/{pp(rem['dP'])} |")
    lines+=['','逐轨贡献使用预测帧和给定首框的实际帧权重，按该轨对整体平均 (S+P)/2 差值的绝对贡献找最大轨。去轨后对剩余帧重新归一化。','',
            '## 写回、身份与持续漂移','','同一行均为“本权重原生→本策略”。几何错误为精确 IoU<0.5；身份不足为最终唯一支持的本车框内点占比低于 0.5，二者可重叠。这里的“本车”和“其他 Car”按包围框占点作离线近似，同一点优先归本车，余下点包含未标注物体和背景。几何、身份与超低点数分别报告。兼容错写为几何错误、身份不足或最终唯一支持少于三点的并集。持续漂移为中心误差 >2 m 且连续至少三个预测步的帧数。','',
            '| 权重/策略 | 总写回 | 新增/取消 | 兼容错写 | 几何错误 | 身份不足 | 无本车支持 | 邻车占多数 | <3点写回 | 持续漂移帧 | >10 m帧 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        fields=[pair(r,k) for k in ('wrong','geom_bad_write','identity_bad_write','pure_non_target','majority_neighbor','sparse_write','drift_episode_frames','severe')]
        lines.append(f"| [{r['run']}]({r['run']}_write_events.csv) | {pair(r,'write')} | {r['add_write']}/{r['remove_write']} | "+' | '.join(fields)+' |')
    lines+=['','## 恢复与开销','','“深度失测”从首次精确 IoU<0.1 起算；“连续失测”从连续三帧 IoU<0.5 的第一帧起算。均等到第一次三个相邻物理扫描 IoU≥0.5，以三连好的第一帧记恢复时间。每项分数给出已恢复/该臂全部丢失段，轨尾仍未恢复者保留在分母。每份逐段 CSV 还从相同原生丢失起点比较两臂等待时间和右删失。','','| 权重/策略 | 深度失测恢复（原→改） | 连续失测恢复（原→改） | 完整循环秒（原→改） | 取数-推理-提交秒（原→改） |',
            '|---|---:|---:|---:|---:|']
    for r in runs:
        def ratio(num,den):
            return '→'.join(f'{r[k][num]}/{r[k][den]}' for k in ('base','arm'))
        times=['→'.join(f'{v:.1f}' for v in r['time'][k]) for k in ('loop_wall_s','fetch_forward_commit_s')]
        lines.append(f"| [{r['run']}]({r['run']}_recovery.csv) | {ratio('severe_recovered','severe_lost_episodes')} | {ratio('recovered','lost_episodes')} | {times[0]} | {times[1]} |")
    lines+=['','完整循环含逐点身份归因、逐帧诊断，计时止于 gzip 序列化之前。第二列耗时累计同一批调度中取数到状态提交间隔，含 CUDA 同步。一次运行的负载和缓存条件会波动，只报告实测成本。','',
            '## 写回差异之后的 1、3、5 帧','','每项沿同一轨迹，在一臂写入另一臂未写入的扫描建立事件，区分新增和取消。位置为中心距离，速度为可信速度与相邻 GT 中心差分的三维传感器坐标误差（m/s），仅在两臂该未来帧的可信速度均有效时配对；速度有效率另列。裁剪覆盖为各 ROI 保留的本车回波数/该扫描原始本车回波数；无原始回波时不定义。每个度量另列可比较帧数，轨尾缺测右删失。事件常有重叠；这衡量两条真实策略轨迹的后效，包括其他门后续动作，不足以把所有差额归给一次写入。','',
            '| 权重/策略 | 新增写回后 +1/+3/+5 平均定位差（m） | 取消写回后 +1/+3/+5 平均定位差（m） | 1/3/5 帧速度、主备覆盖、采样和漂移 |','|---|---:|---:|---|']
    import csv
    for r in runs:
        name=r['run']
        with (path/(name+'_horizon_summary.csv')).open() as f:
            rows=list(csv.DictReader(f))
        groups=[' / '.join(f"{float(z['pos_delta']):+.3f}" if z['pos_delta'] else '无样本' for z in rows if z['direction']==direct)
                for direct in ('add','remove')]
        lines.append(f"| {name} | {groups[0]} | {groups[1]} | [汇总]({name}_horizon_summary.csv) · [事件]({name}_horizons.csv) |")
    lines+=['','### E58 的实际分叉',
            '',
            '0020/123 的 scan 598 两臂输入点池和四框一致。q0 有 3 个支持，其中 2 个本车、0 个邻车，精确 IoU 0.66447、T 0.51185。原生更新可信位置，T=0.60 臂拒绝。两侧 +1/+3/+5 的定位误差分别为 0.386/0.373/0.146 m 和 0.408/0.397/0.227 m。+1 扫两侧都采到 3 个本车点，原生只用主窗，改法启用备用窗；+3、+5 的备用窗状态相反。scan 620 起原生深度失测，46 帧后开始连续三扫合格，改法到轨尾 217 个预测步仍未恢复。这一长差异包含后续多次写入、选框与采样反馈。[原始写回事件](e58_t60_write_events.csv) · [状态后效](e58_t60_horizons.csv) · [逐段恢复](e58_t60_recovery.csv)',
            '',
            '原生 E58 有 108 次在前一测量不可信之后重获可信位置却未恢复速度，其中 107 次仍有下一帧，这 107 次均立即只用主窗。10 次下一扫描原始云存在本车回波而主窗未覆盖。要检验保留备用窗能否救回这些帧，需要保存旧可信锚点及其速度分支，并量化备用点挤占主窗额度的代价。[完整状态计数](e58_n2.json)',
            '',
            '相同物理轨迹、扫描、前态下的直接差异以面板首个分叉批和同前态重放核实。后续的同批轨迹会因输入/数值路径变化而间接受影响；每个 JSON 分别列出点池、框、支持、评分、选框、strong、写回、速度与搜索的首个差异。每臂的 `*_stage_changes.csv` 逐一扫描标识变化字段，未出现的扫描所有列均相同。']
    (path/'CLOSED.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    render(parser.parse_args().path)
