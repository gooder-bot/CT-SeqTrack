"""v41 Full 恢复链；工程消融仍保留 B0/B1/M 接口。"""
import hashlib
from dataclasses import replace
import torch
from torch import nn

from .input import online_batch, loss_batch
from .input_checks import input_check_scope
from .observation import B0Observation, foreground_containment_offset
from .decoder import SharedHypothesisDecoder
from .prior import PhysicalTimePrior, empty_prior
from .attention import configure_attention_modules, native_attention_restore
from .multistep import FutureMotionHead, compute_multistep_loss
from .base_losses import compute_losses as base_losses
from .config import normalize_config, recipe_scope
from .contracts import CandidateSet, SelectionDecision, CommitDecision, TrackOutput
from .verification import FinalBoxVerifier, final_candidate_support, build_current_pool
from .recovery import RecoveryResidualHead
from .identity import JOINT_PRIORITY
from .q0_lateral import Q0LateralHead, lateral_losses


def build_candidates(decoder, observation, batch, prior, *, enable_b1=True, recovery=None, local_vote=None):
    """仅旧三框内部去重；R 即使同几何也保留当前测量资格。"""
    if recovery is not None and local_vote is not None:
        raise ValueError('slot 3 requires one measurement source')
    fourth = local_vote if local_vote is not None else recovery
    recovery_box = batch['fallback_box'].detach() if fourth is None else fourth.box.detach()
    boxes = torch.stack((decoder.q0_box, prior.box.to(decoder.q0_box),
                         batch['fallback_box'].detach().to(decoder.q0_box),
                         recovery_box.to(decoder.q0_box)), 1)
    if not bool(torch.isfinite(boxes).all()):
        raise FloatingPointError('v41 position candidates must be finite')
    real = observation.sequence_valid.detach().bool()
    prior_available = torch.full_like(real, bool(enable_b1))
    recovery_valid = torch.zeros_like(real) if fourth is None else fourth.valid.detach().bool()
    raw_valid = torch.stack((real, prior_available, torch.ones_like(real), recovery_valid), -1)
    measurement = torch.stack((real, torch.zeros_like(real), torch.zeros_like(real), recovery_valid), -1)
    valid = raw_valid.clone()
    alias = torch.full_like(valid, -1, dtype=torch.long)
    detached = boxes.detach()
    for later in range(1, 3):
        for earlier in range(later):
            delta = detached[:, later]-detached[:, earlier]
            angle = torch.atan2(delta[:, 3].sin(), delta[:, 3].cos()).abs()
            same = (delta[:, :3].abs().amax(-1) <= 1e-4) & (angle <= 1e-5)
            duplicate = valid[:, later] & valid[:, earlier] & same
            alias[:, later] = torch.where(duplicate, earlier, alias[:, later])
            valid[:, later] &= ~duplicate
    # 全空 q0 显示真正来源：B1 用 prior 槽，B0 直接用 trusted-CV 槽。
    alias[:, 0] = torch.where(~real, 1 if enable_b1 else 2, alias[:, 0])
    if not bool(valid.any(-1).all()):
        raise RuntimeError('v41 requires a finite position candidate')
    return CandidateSet(boxes, valid, raw_valid, alias, ~real,
        decoder.q0_quality_logits, measurement)


def select_candidates(candidates, verification, observation, batch, *, apply_policy=True,
                      joint=None, local_vote=None, k0_odometry=False):
    """零 margin，精确同分 q0→R→prior→fallback；传播永不获得可信资格。"""
    valid = candidates.valid
    b, device = len(valid), valid.device
    row = torch.arange(b, device=device)
    legacy = candidates.q0_quality_logits.sigmoid()
    if not bool(torch.isfinite(candidates.boxes).all()) or not bool(torch.isfinite(legacy).all()):
        raise FloatingPointError('nonfinite v41 candidate or legacy q0 quality')
    if k0_odometry and (not apply_policy or joint is not None or local_vote is None):
        raise ValueError('K0 requires the four-slot local vote selection')
    if apply_policy:
        if verification is None:
            raise ValueError('v41 Full requires the independent verifier')
        if not bool(torch.isfinite(verification.logits).all()):
            raise FloatingPointError('nonfinite v41 verifier logits')
        utility = verification.utility
        if local_vote is not None:
            choose = valid[:, 3] & (local_vote.relative_gain > 0.)
            selected = torch.where(choose, 3, local_vote.rival_index)
        else:
            priority = torch.tensor(JOINT_PRIORITY if joint is not None else (0, 3, 1, 2),
                                    device=device, dtype=torch.long)
            ordered = utility.masked_fill(~valid, -torch.inf)[:, priority]
            selected = priority[ordered.argmax(-1)]
        candidate_trust = torch.where(candidates.measurement_candidate,
            verification.logits[..., 2].sigmoid(), 0.)
    else:
        # B0 不伪造 B1 候选；全空时按真实的可用传播来源输出。
        propagation = torch.where(candidates.raw_valid[:, 1],
            torch.ones(b, device=device, dtype=torch.long),
            torch.full((b,), 2, device=device, dtype=torch.long))
        selected = torch.where(candidates.raw_valid[:, 0], torch.zeros(b, device=device, dtype=torch.long),
                               propagation)
        candidate_trust = legacy.new_zeros(b, 4)
        candidate_trust[:, 0] = torch.where(candidates.raw_valid[:, 0], legacy, 0.)
    support = final_candidate_support(observation, batch, candidates.boxes) if joint is None else None
    if k0_odometry:
        from .local_vote import select_k0_odometry
        selected = select_k0_odometry(selected, candidates, support['count'], local_vote, batch)
    selected_utility = utility[row, selected] if apply_policy else legacy.new_zeros(b)
    selected_real = (selected == 0) & candidates.raw_valid[:, 0]
    selected_measurement = candidates.measurement_candidate[row, selected]
    trusted_score = candidate_trust[row, selected]
    if joint is None:
        selected_mask, count = support['mask'][row, selected], support['count'][row, selected]
        quality_ok = trusted_score >= .5
    else:
        selected_mask = joint.support_mask[row, selected]
        count = selected_mask.sum(-1)
        # geometry_ok 已由原始 T logit >= 0 得出；概率只供连续质量与诊断使用。
        quality_ok = joint.geometry_ok[row, selected] & joint.identity_ok[row, selected]
    support_mask = selected_mask & selected_measurement[:, None]
    eligible = selected_measurement & (count >= 3) & quality_ok
    accepted = candidates.boxes[row, selected]
    selection = SelectionDecision(selected.detach(), accepted, selected_utility, selected.detach())
    commit = CommitDecision(trusted_score.detach(), legacy.detach(), support_mask.detach(),
                            eligible.detach(), selected.detach())
    # 此旧统计永远只表示实际选中的 q0 quality；不能把 R 的 T 冒充它。
    compatibility_quality = torch.where(selected_real, legacy, 0.)
    return selection, commit, compatibility_quality, candidate_trust


class JointTracker(nn.Module):
    supports_local_diagnostics = True

    def __init__(self, config=None):
        super().__init__()
        self.config = normalize_config(config)
        self.enable_b1 = self.config.enable_b1
        self.enable_m = self.config.enable_m
        self.enable_b3 = self.config.enable_b3
        if (self.enable_m or self.enable_b3) and not self.enable_b1:
            raise ValueError('v41 M/B3 requires B1')
        # 与强 v37 B1 完全同序实例化；新 B3 不消耗公共初始化随机数。
        self.observation = B0Observation(token_count=128, query_context=True,
            coarse_condition=True, time_scale=self.config.time_scale,
            mini_soft_weight=self.config.v41_mini_soft_weight)
        self.decoder = SharedHypothesisDecoder(prior_dim=128, dropout=.2, query_context=True,
            time_scale=self.config.time_scale, initial_context=True, local_observation=True,
            query_count=self.config.v41_decoder_query_count)
        # B0 先完成相同 decoder 初始化再移除 adapter，公共有效参数抽样不偏移。
        if not self.enable_b1:
            self.decoder.prior_adapter = None
        # B0 初始化时消费与 B1 相同的随机流，但不注册/保留/执行 prior。
        # 工程消融的公共初始化结束 RNG 一致，B0 optimizer 中也无死参数。
        initialized_prior = PhysicalTimePrior(self.config.time_scale, self.config.v31_temporal_backend)
        self.prior = initialized_prior if self.enable_b1 else None
        del initialized_prior
        self.execution_profile = self.config.execution_profile
        if self.execution_profile != 'optimized_fp32':
            raise ValueError('v41 dense backbone/projections require optimized_fp32; BF16 is attention-core only')
        self.observation.execution_profile = self.decoder.execution_profile = self.execution_profile
        configure_attention_modules(self.decoder, backend=self.config.v41_attention_backend,
                                    eval_fa2_restore=self.config.v41_eval_fa2_restore)
        with torch.random.fork_rng(devices=[]):
            self.verifier = FinalBoxVerifier(self.config.time_scale) if self.enable_b3 else None
        use_local = bool(self.config.get('v41_local_vote', False))
        if use_local and (not self.enable_b3 or self.config.v41_joint_search or self.config.v41_q0_lateral):
            raise ValueError('four-slot local vote requires Full with joint search and lateral head disabled')
        self.local_vote_head = self.local_gate = None
        with torch.random.fork_rng(devices=[]):
            self.recovery_head = RecoveryResidualHead() if self.enable_b3 and not use_local else None
            if use_local:
                from .local_vote import LocalVoteHead, LocalGainGate
                self.local_vote_head = LocalVoteHead()
                self.local_gate = LocalGainGate()
        self.support_center = None
        if self.config.get('v41_support_center', False):
            from .support_center import SupportCenter
            if not use_local:
                raise ValueError('support-center correction requires four-slot local voting')
            self.support_center = SupportCenter()
            self.local_vote_head.paired_eval_shapes = True
        self.joint_search = None
        if self.config.v41_joint_search:
            from .joint_observation import JointSearchObservation
            with torch.random.fork_rng(devices=[]):
                self.joint_search = JointSearchObservation()
        # 私有、稳定命名的 CPU 初始化 RNG；既不扰动公共参数，也不初始化 CUDA。
        with torch.random.fork_rng(devices=[]):
            seed = int.from_bytes(hashlib.sha256(
                f'{self.config.seed}:ct_v40:multistep'.encode('utf-8')).digest()[:8], 'little') % (2**63)
            torch.random.default_generator.manual_seed(seed)
            self.multistep = FutureMotionHead(self.config.time_scale) if self.enable_m else None
        self.q0_epoch = 1  # host 对训练、辅助流和独立评估设置实际的 1-based 轮号
        self.q0_lateral = None
        if self.config.v41_q0_lateral:
            with torch.random.fork_rng(devices=[]):
                self.q0_lateral = Q0LateralHead()
            self.decoder.emit_q0_context = True

    def plan_prior(self, batch):
        with recipe_scope(self.config):
            prepared = online_batch(batch, joint_search=self.config.v41_joint_search)
            with torch.autocast(device_type=prepared['points'].device.type, enabled=False):
                return self.prior(prepared) if self.enable_b1 else empty_prior(prepared)

    def _finish_forward(self, prepared, prior, observation, decoder, pool, include_local_diagnostics,
                        *, use_recovery):
        recovery = None
        if self.recovery_head is not None and use_recovery:
            seed = prepared['recovery_seed_box']
            seed_valid = prepared['recovery_seed_valid']
            options = {} if include_local_diagnostics else dict(diagnostics=False)
            feature, statistics = self.verifier.read_local(
                pool, seed[:, None], seed_valid[:, None], prepared['box_size'], **options)
            recovery = self.recovery_head(feature[:, 0], seed, prepared['box_size'],
                statistics['local_point_mask'][:, 0], seed_valid)
        if self.support_center is not None:
            decoder.support_center = self.support_center.before_vote(prepared, prior, observation, decoder.q0_box)
            decoder.q0_box = decoder.support_center.box
        local = (self.local_vote_head(pool, prepared, decoder.q0_box)
                 if self.local_vote_head is not None else None)
        if self.support_center is not None:
            self.support_center.after_vote(decoder.support_center, observation, local)
            decoder.q0_box = decoder.support_center.box
        candidates = build_candidates(decoder, observation, prepared, prior,
            enable_b1=self.enable_b1, recovery=recovery, local_vote=local)
        # 修正后的 R 重新读取最终几何；不把 seed 支持错当成最终框支持。
        verification = (self.verifier(candidates, observation, prepared, prior, pool=pool,
            include_local_diagnostics=include_local_diagnostics) if self.enable_b3 else None)
        joint = None
        if self.joint_search is not None:
            from .joint_candidates import combine_joint_candidates
            observed = self.joint_search(prepared, observation, decoder, prior, pool,
                                         candidates.boxes, candidates.raw_valid)
            candidates, verification, joint = combine_joint_candidates(
                candidates, verification, observed, pool, remote_position_valid=observed.remote_position_valid)
        if local is not None:
            features = self.local_vote_head.gate_features(local, candidates, verification, pool, prepared['box_size'])
            local.relative_gain = self.local_gate(features)
        decision, commit, quality, candidate_trust = select_candidates(
            candidates, verification, observation, prepared, apply_policy=self.enable_b3, joint=joint,
            local_vote=local, k0_odometry=self.config.v41_k0_odometry)
        return TrackOutput(decision.accepted_box, decision.selected_index, quality, prior, observation,
            decoder, candidates, verification, decision, commit,
            candidates.q0_quality_logits.sigmoid(), decision.output_utility,
            candidate_trust, candidates.q0_is_fallback, recovery, reference_geometry=include_local_diagnostics,
            joint=joint, local_vote=local)

    def _decode(self, prepared, prior, observation, pool, include_local_diagnostics):
        descriptor = (observation.history_descriptor if self.decoder.initial_context
                      and self.decoder.context_time_scale == self.observation.context_time_scale else None)
        decoder_observation = observation
        if self.config.v41_foreground_containment:
            offset, count = foreground_containment_offset(observation, prepared)
            coarse = observation.coarse_box
            # 只把几何位移当常量；Decoder 到原 B0 中心及航向的梯度仍然连通。
            seed = torch.cat((coarse[:, :3] + offset, coarse[:, 3:]), dim=-1)
            decoder_observation = replace(observation, coarse_box=seed)
        decoder = self.decoder(decoder_observation, prepared, prior, current_pool=pool, shared_descriptor=descriptor,
                               include_local_diagnostics=include_local_diagnostics)
        if self.config.v41_foreground_containment and include_local_diagnostics:
            decoder.containment_offset = offset
            decoder.containment_count = count
        if self.q0_lateral is not None:
            estimate = self.q0_lateral(decoder, observation, pool, prepared['box_size'],
                                       apply=self.q0_epoch > self.config.v41_q0_lateral_warmup_epochs)
            decoder.lateral = estimate
            decoder.q0_box = estimate.box
        return decoder

    def forward(self, batch, prior=None, *, include_local_diagnostics=True):
        with input_check_scope(), recipe_scope(self.config), torch.autocast(device_type=batch['points'].device.type, enabled=False):
            prepared = online_batch(batch, joint_search=self.config.v41_joint_search)
            if not self.enable_b1:
                # 外部传入的 learned prior 也不能绕过 B0 消融。
                prior = empty_prior(prepared)
            elif prior is None:
                prior = self.prior(prepared)
            observation = self.observation(prepared)
            pool = build_current_pool(observation, prepared, live_features=True) if self.enable_b3 else None
            decoder = self._decode(prepared, prior, observation, pool, include_local_diagnostics)
            # 四槽推理保留稳定的槽位与权重布局，R 缺席时没有候选或测量资格。
            # 六槽的 R 还参与身份竞争。两种配方的训练都保留恢复头和对应监督。
            return self._finish_forward(prepared, prior, observation, decoder, pool, include_local_diagnostics,
                                        use_recovery=self.training or self.joint_search is not None)

    def forward_aux(self, batch, *, include_local_diagnostics=True):
        """整轨辅助流隔离 B0/B1/decoder/q0，训练 B3、R 及已启用的联合搜索头。

        host 隔离 RNG、管理独立状态事务；此处精确恢复每个子模块原模式，
        不用整树 train() 破坏主训练既有的 BN 局部隔离。
        """
        if not self.enable_b3:
            raise ValueError('v41 recovery auxiliary stream requires Full')
        with input_check_scope(), recipe_scope(self.config), torch.autocast(device_type=batch['points'].device.type, enabled=False):
            prepared = online_batch(batch, joint_search=self.config.v41_joint_search)
            upstream = (self.observation, self.decoder, self.prior, self.q0_lateral)
            modes = [(module, module.training) for root in upstream if root is not None for module in root.modules()]
            try:
                for root in upstream:
                    if root is not None:
                        root.eval()
                with torch.no_grad(), native_attention_restore():
                    prior = self.prior(prepared)
                    observation = self.observation(prepared)
                    pool = build_current_pool(observation, prepared)
                    decoder = self._decode(prepared, prior, observation, pool, include_local_diagnostics)
            finally:
                for module, training in modes:
                    module.training = training
            return self._finish_forward(prepared, prior, observation, decoder, pool, include_local_diagnostics,
                                        use_recovery=True)

    def compute_aux_losses(self, batch, output):
        if not self.enable_b3:
            raise ValueError('v41 recovery auxiliary losses require Full')
        with recipe_scope(self.config):
            from .losses import compute_recovery_losses
            prepared = loss_batch(batch)
            losses = compute_recovery_losses(prepared, output,
                recovery_weight=float(self.config.get('v41_recovery_weight', .1)),
                require_recovery=self.local_vote_head is None)
            if self.training and self.local_gate is not None:
                self.local_gate.observe(output.local_vote, output.supervision_targets)
                if self.support_center is not None:
                    self.support_center.observe(output.decoder.support_center, prepared)
            return losses

    def start_support_center_epoch(self):
        if self.support_center is not None:
            self.support_center.start_epoch()

    def fit_support_center(self):
        return None if self.support_center is None else self.support_center.fit_pending()

    def reset_local_gate_statistics(self):
        if self.local_gate is not None:
            self.local_gate.reset()

    def fit_local_gate(self):
        return None if self.local_gate is None else self.local_gate.fit()

    def compute_losses(self, batch, output):
        with recipe_scope(self.config):
            prepared = loss_batch(batch)
            weighting = self.config.v41_q0_center_weighting
            if not self.enable_b3:
                losses = base_losses(prepared, output, enable_b1=self.enable_b1, q0_center_weighting=weighting)
            else:
                from .losses import compute_losses
                losses = compute_losses(prepared, output, enable_b1=self.enable_b1,
                    recovery_weight=float(self.config.get('v41_recovery_weight', .1)), q0_center_weighting=weighting,
                    require_recovery=self.recovery_head is not None and (self.training or self.joint_search is not None))
            if output.decoder.lateral is not None:
                extra = lateral_losses(output.decoder.lateral, prepared)
                losses.update(extra)
                losses['loss_total'] = losses['loss_total'] + sum(extra.values())
            # M 只属于训练损失。评测即使主动请求基础 loss，也不读取未来标签。
            if self.enable_m and self.training:
                motion = compute_multistep_loss(prepared, output.prior, self.multistep,
                    weight=self.config.v41_m_weight, horizon_weights=(1., .5))
                losses.update(motion)
                losses['loss_total'] = losses['loss_total'] + motion['loss_contribution_m']
            return losses
