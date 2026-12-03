"""v41 同一 Adam 的显式后端在新建和恢复后的首步均生效。"""
from copy import deepcopy
import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from models.ctseqtrackv41 import CTSEQTRACKV41


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_adam_backend_after_loading_opposite_optimizer_state(enabled, device):
    config = {} if enabled else {'v41_adam_foreach': False}
    donor = nn.Linear(3, 2, device=device)
    previous = torch.optim.Adam(donor.parameters(), lr=2e-5, betas=(.5, .999), eps=1e-6,
                                foreach=not enabled, fused=False)
    for param in donor.parameters():
        param.grad = torch.ones_like(param)
    previous.step()

    host = CTSEQTRACKV41(config, tracker=deepcopy(donor))
    optimizer = host.configure_optimizers()['optimizer']
    assert optimizer.param_groups[0]['foreach'] is enabled
    optimizer.load_state_dict(deepcopy(previous.state_dict()))
    assert optimizer.param_groups[0]['foreach'] is not enabled
    before = deepcopy(optimizer.state_dict())
    for state in optimizer.state.values():
        state['step'] = state['step'].to(device)  # 模拟 Lightning 恢复后的设备搬运
    host.trainer = SimpleNamespace(optimizers=[optimizer])
    host.on_train_start()

    assert optimizer.defaults['foreach'] is enabled
    group = optimizer.param_groups[0]
    assert group['foreach'] is enabled and group['fused'] is False
    assert group['lr'] == 2e-5 and group['betas'] == (.5, .999) and group['eps'] == 1e-6
    for param, recorded in zip(group['params'], before['state'].values()):
        state = optimizer.state[param]
        assert state['step'].device.type == 'cpu' and state['step'].item() == 1
        assert torch.equal(state['exp_avg'], recorded['exp_avg'])
        assert torch.equal(state['exp_avg_sq'], recorded['exp_avg_sq'])
        param.grad = torch.ones_like(param)

    adam = importlib.import_module('torch.optim.adam')
    backend = '_multi_tensor_adam' if enabled else '_single_tensor_adam'
    with patch.object(adam, backend, wraps=getattr(adam, backend)) as calls:
        optimizer.step()
        calls.assert_called_once()
    previous.step()
    for actual, reference in zip(host.parameters(), donor.parameters()):
        assert torch.equal(actual, reference)
        assert optimizer.state[actual]['step'].item() == 2
