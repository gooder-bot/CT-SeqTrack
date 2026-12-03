"""E58 PointNet 推理副本；调用前须严格加载权重并执行 eval()。"""
from copy import deepcopy

import torch
from torch import nn


@torch.no_grad()
def folded_observation(observation):
    """只返回独立的评估用 B0。替换三种 PointNet 内相邻的投影和 BN。"""
    if any(layer.training for layer in observation.modules()):
        raise ValueError("first load the checkpoint and put B0 in eval mode")
    if observation.execution_profile != 'optimized_fp32':
        raise ValueError("this experiment is scoped to optimized_fp32")
    result = deepcopy(observation)
    for name, block_lists in (
        ('seg_pointnet', ('seq_per_point', 'seq_per_point2')),
        ('mini_pointnet', ('per_point', 'hidden')),
        ('feature_pointnet', ('seq_per_point', 'seq_per_point2')),
    ):
        network = getattr(result, name)
        for attr in block_lists:
            blocks = getattr(network, attr)
            for i, block in enumerate(blocks):
                proj, bn, relu = block
                if not (isinstance(bn, nn.BatchNorm1d) and isinstance(relu, nn.ReLU)
                        and bn.track_running_stats and bn.affine):
                    raise ValueError(f'unexpected PointNet layout: {name}/{attr}/{i}')
                if isinstance(proj, nn.Conv1d) and proj.kernel_size == (1,):
                    proj = torch.nn.utils.fusion.fuse_conv_bn_eval(proj, bn)
                    # packed point_blocks() 显式解构三个模块。masked_sequence 在稀疏回退
                    # 时会在投影后应用 mask，折叠偏置不会泄漏到无效点或空组。
                    blocks[i] = nn.Sequential(proj, nn.Identity(), relu)
                elif attr == 'hidden' and isinstance(proj, nn.Linear):
                    proj = torch.nn.utils.fusion.fuse_linear_bn_eval(proj, bn)
                    blocks[i] = nn.Sequential(proj, relu)
                else:
                    raise ValueError(f'unsupported projection at {name}/{attr}/{i}')
    return result.eval().requires_grad_(False)
