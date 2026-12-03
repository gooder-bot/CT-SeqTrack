"""V41 Full KITTI 配置；训练执行参数可调，恢复链算法合同保持。"""
import hashlib
import json
import math
from pathlib import Path

from utils.config import load_yaml_config
from utils.execution_lab import execution_scope
from utils.execution_profile import validate_execution_profile
from utils.time_config import engineering_time_defaults, validate_time_config, hash_time_manifest_paths
from .cpu_geometry import backend_identity
from .identity import (SCHEMA, EXECUTION_REVISION, JOINT_CANDIDATES, JOINT_PRIORITY, JOINT_MEASUREMENTS,
                       JOINT_SEARCH_POLICY, JOINT_STATE_POLICY, JOINT_SELECTION_POLICY,
                       LOCAL_VOTE_CANDIDATES, LOCAL_VOTE_SELECTION)


# 数值和字段名沿用已验证的强 B1；定义由本版本持有，不再适配旧模型。
SHARED_DEFAULTS = dict(
    v31_temporal_backend='cfc',
    dataset='kitti_mf', version='kitti_tracking', category_name='Car',
    path='/home/lishengjie/data/cxtrack/training', ct_coordinate_mode='sensor_relative',
    ct_partition_seed=42, ct_frame_stride=1, ct_pointcloud_cache_bytes=268435456,
    kitti_frame_period=.1, hist_num=3, point_sample_size=1024,
    bb_scale=1.25, bb_offset=2., time_scale=.5,
    v31_long_window=8, v31_curriculum_epochs=10,
    v32_reserve_windows=112, v32_seed_translation=.3, v32_seed_yaw_degrees=1.5,
    batch_size=16, workers=4, seed=42, epoch=60, wd=0.,
    lr_decay_step=20, lr_decay_rate=.2, lr_warmup_steps=0,
    trainer_devices=1, accelerator='auto', precision=32,
    dynamics_time_mode='true', dynamics_time_manifest=None,
    v31_evaluate_late3=True, ct_engineering_check=False,
    limit_train_batches=1., limit_val_batches=1.,
    checkpoint=None, init_checkpoint=None, test=False, log_dir=None,
    cfg=None, eval_checkpoint_epoch=None)
V35_DEFAULTS = dict(v35_seed_policy='initial_exact_other_perturbed_v1',
    v35_history_descriptor_dim=33, v35_local_neighbors=16, v35_local_radius=1.0,
    v35_local_input_dim=69, v35_train_diagnostics=True)


class TrackingConfig(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


RECIPES = {
    'b0': dict(arm='b0', enable_b1=False, enable_m=False, enable_b3=False),
    'b1': dict(arm='b1', enable_b1=True, enable_m=False, enable_b3=False),
    'b1_mtp': dict(arm='b1_mtp', enable_b1=True, enable_m=True, enable_b3=False),
    'full': dict(arm='full', enable_b1=True, enable_m=True, enable_b3=True),
}
for _spec in RECIPES.values():
    _spec.update(lr_milestones=[20, 40],
                 search_policy='dual_roi_guard_v1' if _spec['enable_b3'] else 'accepted_only')
DEFAULTS = dict(SHARED_DEFAULTS, **V35_DEFAULTS,
    net_model='ctseqtrackv41', experiment_family='ct_seqtrack_v41',
    experiment_name='ct41_full_kitti_car_scratch_seed42',
    tag='v41_full_kitti_car_seed42', v31_arm='b1', v41_arm='full',
    v41_training_recipe='full', v31_short_window=4,
    lr=.00015, lr_schedule='multistep', lr_milestones=[20, 40],
    check_val_every_n_epoch=1, execution_profile='optimized_fp32', devices=None,
    v41_diagnostics=True, v41_execution_revision=EXECUTION_REVISION,
    v41_selection_policy='q0_recovery_prior_fallback_tie_v1',
    v41_state_policy='selected_current_measurement_trusted_v1',
    v41_main_policy='dense_b0_optional_concat_b1_v1',
    v41_q0_center_weighting='uniform', v41_joint_search=False, v41_joint_latency=False,
    v41_q0_lateral=False, v41_q0_lateral_warmup_epochs=10,
    v41_q0_lateral_replay=False, v41_q0_replay_manifest=None, v41_joint_replay=None,
    v41_patrol_seconds=1., v41_weak_patrol_seconds=.2,
    v41_history_training='legacy', v41_history_bank=None, v41_fixed_replay_bank=None,
    v41_local_vote=False, v41_local_prefix_bank=None, v41_support_center=False,
    v41_mini_soft_weight=False, v41_decoder_query_count=32,
    v41_foreground_containment=False, v41_k0_odometry=False, v41_oxts_path=None,
    v41_activation_policy='active_from_epoch1_v1',
    v41_gain_margin=0., v41_trust_threshold=.5, v41_min_support=3,
    v41_duplicate_xyz_tolerance=1e-4, v41_duplicate_yaw_tolerance=1e-5,
    enable_b1=True, enable_m=True, enable_b3=True,
    v41_search_policy='dual_roi_guard_v1',
    v41_search_main_quota=768, v41_search_backup_quota=256, v41_search_max_age=1.5,
    v41_m_weight=.05, v41_m_horizons=[2, 4], v41_m_horizon_weights=[1., .5],
    v41_attention_backend='fa2_varlen', v41_attention_precision='qkv_bf16_only',
    v41_adam_foreach=True, v41_eval_fa2_restore=True,
    v41_memory_logging=False,
    v41_recovery_weight=.1, v41_aux_fraction=.25, v41_aux_loss_weight=.25,
    v41_train_preload_offset=10., v41_kitti_geometry='open3dsot_velodyne_v1',
    console_mode='auto', progress_refresh_seconds=1., plain_log_interval_seconds=30.,
    log_every_n_steps=50, diagnostics_level='summary', full_diagnostic_epochs=[],
    tensorboard=False, eval_split='test', checkpoint_every_n_epochs=1,
    report_checkpoint='best_precision', report_last_k=3)
POLICY_KEYS = tuple(key for key in DEFAULTS if key.startswith('v41_') and key.endswith('_policy'))
FIXED_B3_KEYS = ('v41_gain_margin', 'v41_trust_threshold', 'v41_min_support',
                'v41_duplicate_xyz_tolerance', 'v41_duplicate_yaw_tolerance')


def run_directory_tag(config, *, explicit_tag=False):
    # B 继承 Full 的默认 tag，仅为自动目录区分这两组。
    if (not explicit_tag and config.tag == DEFAULTS['tag']
            and config.v41_q0_center_weighting == 'inverse_lwh'):
        return config.tag + '-q0-inverse-lwh'
    return config.tag


def recipe_identity(config):
    name = config.get('v41_training_recipe')
    if not isinstance(name, str) or name not in RECIPES:
        raise ValueError('unknown v41 training recipe: ' + str(name))
    options = list(config.get('v41_engineering_options', ('unique_mask',)))
    identity = dict(recipe=name, implementation_id='v41_current_point_recovery_packed_v4',
        cpu_geometry=backend_identity(),
        execution_revision=EXECUTION_REVISION,
        projection='concat', options=options, prior_read_applicable=False,
        q0_center_weighting=config.get('v41_q0_center_weighting', 'uniform'),
        arm=RECIPES[name]['arm'], lr_milestones=list(config.get('lr_milestones', ())),
        optimization={key: config.get(key) for key in (
            'epoch', 'batch_size', 'seed', 'lr', 'wd', 'lr_schedule',
            'lr_decay_step', 'lr_decay_rate', 'lr_warmup_steps', 'lr_stage_values')},
        enabled={key: RECIPES[name][key] for key in ('enable_b1', 'enable_m', 'enable_b3')},
        search_policy=RECIPES[name]['search_policy'],
        attention_backend=config.get('v41_attention_backend', 'fa2_varlen'),
        attention_precision='qkv_bf16_only', m_weight=.05, m_horizons=[2, 4],
        search_quota=[768, 256], search_max_age_seconds=1.5,
        active_from_epoch=1, candidates=['q0', 'prior', 'trusted_propagation', 'recovery_measurement'],
        tie_priority=[0, 3, 1, 2], measurement_sources=[0, 3],
        recovery=dict(type='current_local_xyz_residual_v1', bound='one_box_size', weight=.1,
                      training_enabled=RECIPES[name]['enable_b3'],
                      inference_enabled=bool(config.get('v41_joint_search', False))),
        auxiliary=dict(fraction=.25, loss_weight=.25, main_optimizer_steps_unchanged=True),
        kitti_geometry=config.get('v41_kitti_geometry', 'open3dsot_velodyne_v1'), train_preload_offset=10.,
        duplicate_xyz_tolerance=1e-4, duplicate_yaw_tolerance=1e-5)
    if config.get('v41_joint_search', False):
        identity.update(implementation_id='v41_joint_search_v1', candidates=list(JOINT_CANDIDATES),
            tie_priority=list(JOINT_PRIORITY), measurement_sources=list(JOINT_MEASUREMENTS),
            search_policy=JOINT_SEARCH_POLICY, state_policy=JOINT_STATE_POLICY, selection_policy=JOINT_SELECTION_POLICY,
            max_extra_raw_ids=256, coarse_top_k=3, patrol_seconds=config.get('v41_patrol_seconds', 1.),
            weak_patrol_seconds=config.get('v41_weak_patrol_seconds', .2),
            remote_confirmation='next_independent_scan', geometry_target='exact_iou_at_least_half',
            replay='causal_auxiliary_bank_every_fourth_singleton')
    history_mode = config.get('v41_history_training', 'legacy')
    if history_mode != 'legacy':
        single = history_mode == 'single_view_cgp'
        identity.update(history_training=history_mode,
            augmentation='cross_scene_density_xyz_segment_locked_last_v1',
            queue='single_view_physical_endpoints_v1' if single else 'common_curriculum_physical_batches_v1')
        if single:
            identity['ordinary_sampling'] = dict(views_per_endpoint=1, window_length=1,
                eligible_clean_probability=.25, eligible_perturbed_probability=.75)
        if config.get('v41_joint_replay') != 'previous_epoch':
            identity['replay'] = ('own_e2_natural_same_endpoint_branch0_v1' if single
                                  else 'shared_e2_natural_same_endpoint_branch0_v1')
    if config.get('v41_q0_lateral') or config.get('v41_q0_lateral_replay'):
        identity['lateral'] = dict(axis='predicted_q0_width',
            warmup_epochs=config.get('v41_q0_lateral_warmup_epochs', 10), min_unique=3,
            foreground_threshold=.5, max_widths=1, gate_initial_bias=-3.,
            point_loss_weight=1., gate_loss_weight=1.)
        if not config.get('v41_q0_lateral_replay'):
            identity['implementation_id'] += '_q0_lateral'
    if config.get('v41_q0_lateral_replay', False):
        identity.update(implementation_id='v41_q0_lateral_replay_v1',
            replay=dict(donor_epochs=[10, 60], branch=0, maximum_slot_fraction=.5))
    if config.get('v41_local_vote'):
        identity.update(implementation_id='v41_uniform_local_vote_v1', candidates=list(LOCAL_VOTE_CANDIDATES),
            selection_policy=LOCAL_VOTE_SELECTION, tie_priority=[0, 1, 2], recovery=None,
            augmentation='continuous_relative_xy_absolute_z_v1', replay='uniform_train_prefix_pairs_v1',
            reset_state='causal_uniform_ledger_before_window_v1',
            template_initialization='first_box_or_two_adjacent_supported_local_writes_v1',
            gate='standardized_ridge_auxiliary_natural_frequency_v1')
    if config.get('v41_support_center'):
        identity.update(implementation_id='v41_uniform_local_vote_support_center_v1',
            q0_center='train_auxiliary_42d_robust_ridge_next_epoch_v1',
            center_routing='high10_at_085_else_consensus_1m_030_v1',
            eval_shape_matching='paired_local_and_rival_v1')
    if config.get('v41_foreground_containment', config.get('v41_support_center', False)):
        identity['decoder_seed'] = 'foreground_containment_6pt_v1'
    if config.get('v41_k0_odometry'):
        identity['implementation_id'] += '_k0_odometry'
        identity['cold_selection'] = 'zero_support_kitti_oxts_static_world_xy_v1'
    if config.get('v41_mini_soft_weight'):
        identity['mini_current_weight'] = 'seg128_probability_bounded_residual_v1'
    if config.get('v41_decoder_query_count', 32) == 8:
        identity.update(decoder_query_count=8, history_box_reconstruction=False)
    return identity


def recipe_scope(config):
    name = config.get('v41_training_recipe')
    if not isinstance(name, str) or name not in RECIPES:
        raise ValueError('unknown v41 training recipe')
    # 新路径不继承环境/外层工程变量；共同 B1 仅启用已验证的唯一点去重。
    return execution_scope(config.get('v41_engineering_options', ('unique_mask',)),
                           registered_recipe=True)


def normalize_config(config=None):
    supplied = {} if config is None else dict(config)
    if any(not isinstance(key, str) for key in supplied):
        raise ValueError('configuration keys must be strings')
    defaults = dict(DEFAULTS)
    defaults.update(engineering_time_defaults(supplied))
    defaults['v41_foreground_containment'] = supplied.get('v41_support_center', False)
    if 'v41_engineering_options' in supplied:
        options = supplied['v41_engineering_options']
        if (supplied.get('ct_engineering_check') is not True or not isinstance(options, (list, tuple))
                or not all(isinstance(value, str) for value in options)
                or len(options) != len(set(options)) or 'unique_mask' not in options
                or set(options) != {'unique_mask'}):
            raise ValueError('v41_engineering_options supports unique_mask only; concat is fixed')
        defaults['v41_engineering_options'] = ['unique_mask']
    if supplied.get('lr_schedule') == 'piecewise':
        defaults['lr_stage_values'] = ()
    unknown = set(supplied) - set(defaults)
    if unknown:
        raise ValueError('v41 unknown/inactive configuration keys: ' + ', '.join(sorted(unknown)))
    cfg = TrackingConfig(defaults)
    cfg.update(supplied)
    if 'v41_arm' in supplied and 'v41_training_recipe' not in supplied:
        cfg.v41_training_recipe = cfg.v41_arm
    elif 'v41_training_recipe' in supplied and 'v41_arm' not in supplied:
        if isinstance(cfg.v41_training_recipe, str) and cfg.v41_training_recipe in RECIPES:
            cfg.v41_arm = RECIPES[cfg.v41_training_recipe]['arm']
    spec = RECIPES.get(cfg.v41_training_recipe) if isinstance(cfg.v41_training_recipe, str) else None
    if spec is None or cfg.v41_arm != spec['arm']:
        raise ValueError('v41 arm/recipe identity mismatch')
    derived = {key: spec[key] for key in ('enable_b1', 'enable_m', 'enable_b3')}
    derived.update(v41_search_policy=spec['search_policy'], v31_arm='b1' if spec['enable_b1'] else 'b0')
    if cfg.v41_joint_search:
        derived.update(v41_search_policy=JOINT_SEARCH_POLICY, v41_state_policy=JOINT_STATE_POLICY,
                       v41_selection_policy=JOINT_SELECTION_POLICY)
    if cfg.v41_local_vote:
        derived['v41_selection_policy'] = LOCAL_VOTE_SELECTION
    for key, value in derived.items():
        if key in supplied and (type(supplied[key]) is not type(value) or supplied[key] != value):
            raise ValueError('v41 arm-derived field cannot be overridden: ' + key)
        cfg[key] = value
    if 'lr_milestones' not in supplied:
        cfg.lr_milestones = [] if cfg.lr_schedule == 'step' else list(spec['lr_milestones'])
    if cfg.net_model != 'ctseqtrackv41' or cfg.experiment_family != 'ct_seqtrack_v41':
        raise ValueError('v41 model/family identity mismatch')
    if cfg.v41_execution_revision != EXECUTION_REVISION:
        raise ValueError('v41 execution revision mismatch; use the original frozen source')
    if cfg.v41_q0_center_weighting not in ('uniform', 'inverse_lwh'):
        raise ValueError('v41_q0_center_weighting must be uniform or inverse_lwh')
    if type(cfg.v41_decoder_query_count) is not int or cfg.v41_decoder_query_count not in (8, 32):
        raise ValueError('v41_decoder_query_count must be 8 or 32')
    if type(cfg.v41_joint_search) is not bool:
        raise ValueError('v41_joint_search must be bool')
    if type(cfg.v41_local_vote) is not bool:
        raise ValueError('v41_local_vote must be bool')
    if type(cfg.v41_support_center) is not bool or (cfg.v41_support_center and not cfg.v41_local_vote):
        raise ValueError('v41_support_center must be bool and requires the four-slot local vote recipe')
    if type(cfg.v41_foreground_containment) is not bool:
        raise ValueError('v41_foreground_containment must be bool')
    for key in ('v41_adam_foreach', 'v41_eval_fa2_restore', 'v41_mini_soft_weight'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be bool')
    if type(cfg.v41_k0_odometry) is not bool or (cfg.v41_k0_odometry and not cfg.v41_local_vote):
        raise ValueError('v41_k0_odometry must be bool and requires the four-slot KITTI local vote recipe')
    if cfg.v41_oxts_path is not None:
        if not isinstance(cfg.v41_oxts_path, (str, Path)) or not str(cfg.v41_oxts_path).strip():
            raise ValueError('v41_oxts_path requires a directory or ZIP path')
        cfg.v41_oxts_path = str(cfg.v41_oxts_path)
    if cfg.v41_local_vote:
        if (cfg.v41_joint_search or cfg.v41_q0_lateral or cfg.v41_q0_lateral_replay
                or cfg.v41_fixed_replay_bank is not None
                or (cfg.v41_arm, cfg.dataset, cfg.v41_q0_center_weighting, cfg.v41_history_training)
                != ('full', 'kitti_mf', 'uniform', 'window_1448')):
            raise ValueError('local vote requires four-slot KITTI uniform with the 1/4/4/8 history recipe')
    elif cfg.v41_local_prefix_bank is not None:
        raise ValueError('v41_local_prefix_bank requires the local vote recipe')
    for key in ('v41_patrol_seconds', 'v41_weak_patrol_seconds'):
        if type(cfg[key]) not in (float, int) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + ' must be a positive finite interval in seconds')
        cfg[key] = float(cfg[key])
    if cfg.v41_history_training not in ('legacy', 'window_1448', 'four_candidates', 'single_view_cgp'):
        raise ValueError('unknown v41_history_training')
    if cfg.v41_history_training != 'legacy':
        if not cfg.v41_joint_search and not cfg.v41_local_vote:
            raise ValueError('E57 history training requires the joint KITTI Full recipe')
    elif cfg.v41_history_bank is not None or cfg.v41_fixed_replay_bank is not None:
        raise ValueError('history banks require an E57 history training arm')
    if cfg.v41_joint_search and cfg.v41_joint_replay is None:
        cfg.v41_joint_replay = 'previous_epoch' if cfg.v41_history_training == 'legacy' else 'fixed_e2'
    if cfg.v41_joint_replay is not None:
        if not cfg.v41_joint_search or cfg.v41_joint_replay not in ('previous_epoch', 'fixed_e2'):
            raise ValueError('joint replay requires joint search and a supported prefix source')
        if cfg.v41_joint_replay == 'fixed_e2' and cfg.v41_history_training == 'legacy':
            raise ValueError('fixed E2 replay requires an E57 history training arm')
        if cfg.v41_joint_replay == 'previous_epoch' and cfg.v41_fixed_replay_bank is not None:
            raise ValueError('previous-epoch replay is stored in the checkpoint; remove the fixed E2 bank')
    if type(cfg.v41_q0_lateral) is not bool:
        raise ValueError('v41_q0_lateral must be bool')
    if type(cfg.v41_q0_lateral_replay) is not bool:
        raise ValueError('v41_q0_lateral_replay must be bool')
    if cfg.v41_q0_lateral_replay:
        cfg.v41_q0_lateral = True
    if cfg.v41_q0_lateral and not cfg.enable_b3:
        raise ValueError('the q0 lateral head uses the Full current-point pool')
    if type(cfg.v41_q0_lateral_warmup_epochs) is not int or cfg.v41_q0_lateral_warmup_epochs < 0:
        raise ValueError('q0 lateral warmup must be a nonnegative number of epochs')
    if cfg.v41_q0_lateral_replay:
        if (cfg.v41_joint_search or cfg.v41_arm != 'full' or cfg.dataset != 'kitti_mf'
                or cfg.v41_q0_center_weighting != 'uniform' or cfg.dynamics_time_mode != 'true'):
            raise ValueError('uniform E10/E60 prefixes require the original KITTI search state; '
                             'use v41_q0_lateral for a head trained on joint prefixes')
    elif cfg.v41_q0_replay_manifest is not None and not cfg.v41_local_vote:
        raise ValueError('v41_q0_replay_manifest requires the q0 lateral replay recipe')
    if type(cfg.v41_joint_latency) is not bool or (cfg.v41_joint_latency and not cfg.test):
        raise ValueError('v41_joint_latency requires standalone evaluation')
    if cfg.v41_joint_search and (cfg.v41_arm, cfg.dataset, cfg.v41_q0_center_weighting) != ('full', 'kitti_mf', 'uniform'):
        raise ValueError('joint search requires KITTI Full with uniform q0 center weighting')
    if cfg.v41_joint_search and cfg.dynamics_time_mode != 'true':
        raise ValueError('joint independent motion and scan scheduling require physical timestamps')
    validate_execution_profile(cfg)
    if cfg.execution_profile != 'optimized_fp32':
        raise ValueError('v41 requires FP32 backbone/projections; only attention QKV may use BF16')
    if cfg.init_checkpoint is not None:
        raise ValueError('v41 scratch_only forbids --init_checkpoint')
    if cfg.test and not cfg.checkpoint:
        raise ValueError('v41 evaluation requires --checkpoint')
    for key in ('ct_engineering_check', 'v41_diagnostics', 'v35_train_diagnostics',
                'v31_evaluate_late3', 'test', 'v41_memory_logging', 'tensorboard'):
        if type(cfg[key]) is not bool:
            raise ValueError(key + ' must be bool')
    if cfg.devices is not None and (type(cfg.devices) is not int or cfg.devices < 0):
        raise ValueError('devices selects one nonnegative physical GPU ID')
    for key in POLICY_KEYS + FIXED_B3_KEYS:
        if key in derived:
            continue
        if type(cfg[key]) is not type(DEFAULTS[key]) or cfg[key] != DEFAULTS[key]:
            raise ValueError('v41 fixed policy identity mismatch: ' + key)
    for key in ('v41_search_main_quota', 'v41_search_backup_quota', 'v41_search_max_age',
                'v41_m_weight', 'v41_m_horizons', 'v41_m_horizon_weights',
                'v41_attention_precision', 'v41_recovery_weight',
                'v41_aux_fraction', 'v41_aux_loss_weight', 'v41_train_preload_offset', 'v41_kitti_geometry'):
        if type(cfg[key]) is not type(DEFAULTS[key]) or cfg[key] != DEFAULTS[key]:
            raise ValueError('v41 fixed structural contract mismatch: ' + key)
    if cfg.v41_attention_backend not in ('fa2_varlen', 'math'):
        raise ValueError('v41 attention backend must be fa2_varlen or engineering math')
    if not cfg.ct_engineering_check and cfg.v41_attention_backend != 'fa2_varlen':
        raise ValueError('formal v41 requires actual FA2; math fallback is forbidden')
    _validate_shared_configuration(cfg)
    _validate_reporting_configuration(cfg)
    validate_time_config(cfg)
    cfg.lr_milestones = list(cfg.lr_milestones)
    for key in ('time_scale', 'lr', 'bb_scale', 'bb_offset', 'wd'):
        if not math.isfinite(float(cfg[key])):
            raise ValueError('nonfinite v41 configuration value: ' + key)
    if type(cfg.workers) is not int or cfg.workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(cfg.check_val_every_n_epoch) is not int or cfg.check_val_every_n_epoch < 1:
        raise ValueError('check_val_every_n_epoch must be a positive integer')
    if not cfg.ct_engineering_check:
        fixed = dict(point_sample_size=1024,
            v31_short_window=4, v31_long_window=8, v31_curriculum_epochs=10,
            v32_reserve_windows=112, v32_seed_translation=.3, v32_seed_yaw_degrees=1.5,
            dataset='kitti_mf', version='kitti_tracking', category_name='Car',
            ct_coordinate_mode='sensor_relative', v41_arm='full', v41_training_recipe='full',
            ct_partition_seed=42, ct_frame_stride=1, time_scale=.5,
            bb_scale=1.25, bb_offset=2.,
            v31_temporal_backend='cfc', dynamics_time_mode='true',
            precision=32, trainer_devices=1, limit_train_batches=1., limit_val_batches=1.)
        bad = [key for key, value in fixed.items() if cfg[key] != value
               or (key.startswith('limit_') and type(cfg[key]) is not float)]
        if bad:
            raise ValueError('V41 algorithm/data contract mismatch: ' + ', '.join(bad))
    elif cfg.log_dir:
        root = (Path(__file__).resolve().parents[2] / 'artifacts/ct_checks').resolve()
        dest = Path(cfg.log_dir).resolve()
        if root not in (dest, *dest.parents):
            raise ValueError('v41 engineering outputs must be under artifacts/ct_checks')
    return cfg


def _validate_shared_configuration(cfg):
    """检查有效输入与当前已实现的数据、时间和结构约束。"""
    if cfg.v31_temporal_backend not in ('cfc', 'gru'):
        raise ValueError('v31_temporal_backend must be cfc or gru')
    if cfg.dataset not in ('nuscenes_mf', 'kitti_mf'):
        raise ValueError('v41 supports nuScenes and KITTI datasets')
    if cfg.dataset == 'nuscenes_mf':
        if cfg.version not in ('v1.0-mini', 'v1.0-trainval') or cfg.ct_coordinate_mode != 'global':
            raise ValueError('nuScenes requires registered version and global coordinates')
    elif cfg.version != 'kitti_tracking' or cfg.ct_coordinate_mode != 'sensor_relative':
        raise ValueError('KITTI requires kitti_tracking/sensor_relative')
    if type(cfg.trainer_devices) is not int or cfg.trainer_devices != 1:
        raise ValueError('v41 serial per-branch state requires one device per run')
    for name in ('hist_num', 'point_sample_size', 'v31_short_window', 'v31_long_window',
                 'v31_curriculum_epochs', 'batch_size', 'epoch', 'lr_decay_step', 'ct_frame_stride'):
        value = cfg[name]
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    for name in ('seed', 'ct_partition_seed', 'ct_pointcloud_cache_bytes', 'v32_reserve_windows', 'workers'):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(name + ' must be a nonnegative integer')
    for name in ('time_scale', 'lr', 'bb_scale', 'bb_offset', 'wd', 'lr_decay_rate',
                 'v32_seed_translation', 'v32_seed_yaw_degrees', 'kitti_frame_period'):
        if type(cfg[name]) not in (int, float) or not math.isfinite(cfg[name]):
            raise ValueError(name + ' must be a finite number')
    if cfg.hist_num != 3 or type(cfg.precision) is not int or cfg.precision != 32:
        raise ValueError('v41 requires hist_num=3, Trainer FP32 and nonnegative workers')
    if cfg.time_scale <= 0 or cfg.lr <= 0 or cfg.bb_scale <= 0 or cfg.bb_offset < 0:
        raise ValueError('time, optimization and crop scales must be valid')
    if cfg.wd < 0 or cfg.kitti_frame_period <= 0:
        raise ValueError('weight decay must be nonnegative and KITTI frame period positive')
    for name in ('limit_train_batches', 'limit_val_batches'):
        value = cfg[name]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (name == 'limit_train_batches' and value == 0)):
            raise ValueError(name + ' must be finite and valid (validation may be disabled with zero)')
        if type(value) is float and value > 1:
            raise ValueError(name + ' fractions must be <= 1; use an integer batch count')
    if (isinstance(cfg.v32_reserve_windows, bool)
            or int(cfg.v32_reserve_windows) != cfg.v32_reserve_windows or cfg.v32_reserve_windows < 0):
        raise ValueError('v32_reserve_windows must be a nonnegative integer')
    if type(cfg.lr_warmup_steps) is not int or cfg.lr_warmup_steps < 0:
        raise ValueError('lr_warmup_steps must be a nonnegative integer')
    if cfg.lr_schedule not in ('step', 'multistep', 'piecewise') or not isinstance(cfg.lr_milestones, (list, tuple)):
        raise ValueError('requires step, multistep or piecewise and a list of lr_milestones')
    if cfg.lr_warmup_steps > 0 and cfg.lr_schedule != 'multistep':
        raise ValueError('positive lr_warmup_steps requires lr_schedule=multistep')
    milestones = cfg.lr_milestones
    if (any(type(value) is not int or value <= 0 for value in milestones)
            or list(milestones) != sorted(set(milestones))):
        raise ValueError('lr_milestones must be strictly increasing positive integers')
    if (cfg.lr_schedule == 'step' and milestones) or (cfg.lr_schedule != 'step' and not milestones):
        raise ValueError('step uses no lr_milestones; multistep/piecewise requires lr_milestones')
    if not math.isfinite(cfg.lr) or not math.isfinite(cfg.lr_decay_rate) or not 0 < cfg.lr_decay_rate < 1:
        raise ValueError('learning rate must be finite and decay rate must be in (0,1)')
    if cfg.lr_schedule == 'piecewise':
        values = cfg.lr_stage_values
        if (not isinstance(values, (list, tuple)) or len(values) != len(milestones) + 1
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or v <= 0 for v in values)):
            raise ValueError('piecewise requires one positive finite lr_stage_values entry per stage')
        if values[0] != cfg.lr:
            raise ValueError('piecewise lr must equal the first lr_stage_values entry')
        cfg.lr_stage_values = list(values)
    if any(not math.isfinite(float(cfg[key])) or cfg[key] < 0
           for key in ('v32_seed_translation', 'v32_seed_yaw_degrees')):
        raise ValueError('seed perturbation bounds must be finite and nonnegative')
    for key, value in V35_DEFAULTS.items():
        if key != 'v35_train_diagnostics' and (isinstance(cfg[key], bool) or cfg[key] != value):
            raise ValueError('strong B1 fixed architecture identity mismatch: ' + key)


def _validate_reporting_configuration(cfg):
    for key, choices in (
            ('console_mode', ('auto', 'bar', 'plain')),
            ('diagnostics_level', ('summary', 'full')),
            ('eval_split', ('dev', 'test')),
            ('report_checkpoint', ('best_precision', 'last'))):
        if cfg[key] not in choices:
            raise ValueError(key + ' must be one of ' + ', '.join(choices))
    for key in ('progress_refresh_seconds', 'plain_log_interval_seconds'):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be a positive finite number')
    for key in ('log_every_n_steps', 'checkpoint_every_n_epochs', 'report_last_k'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    epochs = cfg.full_diagnostic_epochs
    if (not isinstance(epochs, (list, tuple))
            or any(type(value) is not int or value < 1 for value in epochs)):
        raise ValueError('full_diagnostic_epochs must contain positive integer epochs')
    cfg.full_diagnostic_epochs = sorted(set(epochs))


def load_config(path, overrides=None):
    values = load_yaml_config(path)
    values.update(overrides or {})
    values['cfg'] = str(path)
    return normalize_config(values)


def config_identity(config):
    cfg = normalize_config(config)
    excluded = {'cfg', 'path', 'log_dir', 'tag', 'checkpoint', 'init_checkpoint',
        'test', 'eval_checkpoint_epoch', 'accelerator', 'v31_evaluate_late3', 'devices',
        'console_mode', 'progress_refresh_seconds', 'plain_log_interval_seconds',
        'log_every_n_steps', 'diagnostics_level', 'full_diagnostic_epochs', 'tensorboard',
        'v41_diagnostics', 'v35_train_diagnostics', 'v41_memory_logging',
        'v41_adam_foreach', 'v41_eval_fa2_restore',
        'eval_split', 'checkpoint_every_n_epochs', 'report_checkpoint', 'report_last_k', 'v41_joint_latency'}
    payload = {key: value for key, value in cfg.items() if key not in excluded}
    # 离线清单按内容在启动、训练恢复时比对；独立评估不读训练集清单。
    payload.pop('v41_q0_replay_manifest')
    payload.pop('v41_history_bank')
    payload.pop('v41_fixed_replay_bank')
    payload.pop('v41_local_prefix_bank')
    payload.pop('v41_oxts_path')
    if not cfg.v41_k0_odometry:
        payload.pop('v41_k0_odometry')
    if not cfg.v41_local_vote:
        payload.pop('v41_local_vote')
    if not cfg.v41_mini_soft_weight:
        payload.pop('v41_mini_soft_weight')
    # 已有 32-query 运行采用隐式默认值，保留其配置指纹。
    if cfg.v41_decoder_query_count == 32:
        payload.pop('v41_decoder_query_count')
    if not cfg.v41_support_center:
        payload.pop('v41_support_center')
    if not cfg.v41_foreground_containment:
        payload.pop('v41_foreground_containment')
    # The effective joint replay and lateral settings are already in training_execution_recipe.
    for key in ('v41_joint_replay', 'v41_q0_lateral', 'v41_q0_lateral_warmup_epochs',
                'v41_patrol_seconds', 'v41_weak_patrol_seconds'):
        payload.pop(key)
    if cfg.v41_history_training == 'legacy':
        payload.pop('v41_history_training')
    if not cfg.v41_q0_lateral_replay:
        payload.pop('v41_q0_lateral_replay')
    if not cfg.v41_joint_search:
        payload.pop('v41_joint_search')
    hash_time_manifest_paths(payload)
    payload.update(schema=SCHEMA, evaluation_rng_policy='isolated_split_seed_v2',
                   training_execution_recipe=recipe_identity(cfg))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()
