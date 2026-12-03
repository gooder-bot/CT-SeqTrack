"""每个冻结评测进程使用一份在线策略。训练配置和标签仍按供体协议。"""
N_MIN, TAU_FG, TAU_T = 3, .5, .5
RANK, GAIN = 'ridge', 0.


def configure(n_min, tau_fg, tau_t, rank, gain):
    if n_min not in (1, 2, 3, 4, 6) or not (0 < tau_fg < 1 and 0 < tau_t < 1):
        raise ValueError('invalid evaluation thresholds')
    if rank not in ('ridge', 'b3'):
        raise ValueError(rank)
    global N_MIN, TAU_FG, TAU_T, RANK, GAIN
    N_MIN, TAU_FG, TAU_T, RANK, GAIN = n_min, tau_fg, tau_t, rank, gain


def choose(local, verification):
    if RANK == 'b3':
        u = verification.utility
        return u[:, 3] > u.gather(1, local.rival_index[:, None]).squeeze(1)
    return local.relative_gain > GAIN

