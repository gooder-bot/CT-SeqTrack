"""v41 执行开关通过启动器、正式入口和 YAML 后保持一致。"""
from pathlib import Path
import shlex

import pytest

from models.ct_v41.config import config_identity, normalize_config
from models.ct_v41.entry import parse_config
from tools.launch_ct_v41 import _ct_arguments, parse_args


CONFIG = Path(__file__).resolve().parents[1] / 'cfgs/ct_seqtrack/41_support_center_kitti.yaml'


@pytest.mark.parametrize(('options', 'expected'), [
    ([], (True, True)),
    (['--no-v41_adam_foreach'], (False, True)),
    (['--no-v41_eval_fa2_restore'], (True, False)),
    (['--no-v41_adam_foreach', '--no-v41_eval_fa2_restore'], (False, False)),
])
def test_independent_engine_switches_reach_main_from_launcher(options, expected):
    args = ['--cfg', str(CONFIG), *options]
    launch = parse_args(['--arm', 'full', *args])
    effective = parse_config(shlex.split(_ct_arguments(launch)))
    assert effective == parse_config(args)
    assert (effective.v41_adam_foreach, effective.v41_eval_fa2_restore) == expected


def test_yaml_can_disable_both_and_cli_explicitly_reenable_one(tmp_path):
    path = tmp_path / 'rollback.yaml'
    path.write_text(f'_base_: "{CONFIG.as_posix()}"\n'
                    'v41_adam_foreach: false\nv41_eval_fa2_restore: false\n', encoding='utf-8')
    cfg = parse_config(['--cfg', str(path)])
    assert (cfg.v41_adam_foreach, cfg.v41_eval_fa2_restore) == (False, False)
    launch = parse_args(['--cfg', str(path), '--v41_eval_fa2_restore'])
    effective = parse_config(shlex.split(_ct_arguments(launch)))
    assert (effective.v41_adam_foreach, effective.v41_eval_fa2_restore) == (False, True)


@pytest.mark.parametrize('key', ['v41_adam_foreach', 'v41_eval_fa2_restore'])
def test_engine_switches_require_real_booleans(key):
    with pytest.raises(ValueError, match=key):
        normalize_config({key: 'false'})


def test_switching_execution_paths_keeps_same_training_and_model_identity():
    default = parse_config(['--cfg', str(CONFIG)])
    identity = config_identity(default)
    for foreach, restore in ((False, True), (True, False), (False, False)):
        cfg = normalize_config(dict(default, v41_adam_foreach=foreach, v41_eval_fa2_restore=restore))
        assert config_identity(cfg) == identity
    changed_recipe = normalize_config(dict(default, lr=default.lr / 2))
    assert config_identity(changed_recipe) != identity
