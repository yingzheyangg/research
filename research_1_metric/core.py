"""第三章度量方法的严格实现，以及实验一所需的对照变体。

本文件与第 3.2--3.3 节的公式一一对应：
  * fit_bounds / normalize      -> 3.2.2 固定归一化边界与有效指标集合 K^\\circ
  * entropy_weights             -> 3.3.2(1) 全部指标的熵权法
  * critic_weights              -> 3.3.2(2) 全部指标的 CRITIC 法
  * game_combine                -> 3.3.2(3) 指标层一次博弈论组合赋权
  * calibrate_alpha             -> 3.3.2(3) 的修正：以决策质量标定组合系数
  * dim_weights / dim_scores    -> 3.3.2(4) 维度贡献分析
  * dim_profile_search          -> 3.3.2(4) 的检验：维度配比能否由决策质量恢复
  * topsis                      -> 3.3.2(5) 固定参考空间下的 TOPSIS
  * demand_levels / match_score -> 3.3.2(6) 需求锚定的非对称匹配
非公开节点一律以 np.nan 表示 \\bot，不用 0 填充；对照组 missing='zero_fill'
才刻意使用 0 填充，用于验证 3.4 中“非公开 != 资源为零”的论断。
"""

from dataclasses import dataclass, field

import numpy as np

from . import stats as st
from .scenario import DIMS, DIRECTIONS, IDX, INDICATORS, compatible_mask, hard_requirements

K = len(INDICATORS)
EPS_THETA = 1e-3          # 无量纲稳定项 \epsilon_\theta
COND_MAX = 1e12           # A 病态判据，超过则改用 Moore--Penrose 广义逆
DEADLINE_SHARE = 0.3      # 软需求锚点：单阶段允许占用的截止时间比例
CAPACITY_SOFT_FACTOR = 1.25  # 内存/磁盘软服务目标相对硬门槛的默认倍率


# --------------------------------------------------------------------------
# 3.2.2 数据预处理：固定归一化边界与有效指标集合
# --------------------------------------------------------------------------
def fit_bounds(X, dirs=DIRECTIONS, quantiles=(0.01, 0.99), mode='quantile'):
    """在训练窗口的公开节点记录上确定 (ell_k, u_k) 与有效指标集合 K^circ。

    mode='quantile' 使用预先给定的分位点（第三章做法，抗离群点）；
    mode='minmax'   使用样本极值（经典 min--max 归一化，用作对照）。
    返回 (ell, u, active)，active 为布尔数组，对应 u_k > ell_k。
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError('训练矩阵为空，无法确定归一化边界')
    if mode == 'quantile':
        ell = np.nanquantile(X, quantiles[0], axis=0)
        u = np.nanquantile(X, quantiles[1], axis=0)
    elif mode == 'minmax':
        ell = np.nanmin(X, axis=0)
        u = np.nanmax(X, axis=0)
    else:
        raise ValueError(f'未知的边界模式: {mode}')
    active = u > ell
    return ell, u, active


def normalize(X, ell, u, dirs=DIRECTIONS, active=None):
    """公式 (3.2.2)：把原始指标映射到 [0,1]，方向由 d_k 决定，超界截断。

    无效指标（u_k = ell_k）列返回 np.nan，表示该列不参与任何后续计算。
    输入中的 np.nan（非公开节点）保持 np.nan 传播。
    """
    X = np.asarray(X, dtype=float)
    ell = np.asarray(ell, dtype=float)
    u = np.asarray(u, dtype=float)
    if active is None:
        active = u > ell
    span = np.where(active, u - ell, np.nan)
    up = (X - ell) / span                      # d_k = +1
    down = (u - X) / span                      # d_k = -1
    Z = np.where(np.asarray(dirs) > 0, up, down)
    Z = np.clip(Z, 0.0, 1.0)
    Z[:, ~active] = np.nan
    return Z


def build_train_matrix(Z_all, pub_mask, missing='exclude'):
    """构造训练用归一化矩阵。

    missing='exclude'     第三章做法：只用公开节点记录，非公开节点不进入样本；
    missing='zero_fill'   对照：把非公开节点当作资源为零（z=0）一起统计；
    missing='mean_impute' 对照：用公开节点列均值填补非公开节点。
    """
    Z_all = np.asarray(Z_all, dtype=float)
    pub_mask = np.asarray(pub_mask, dtype=bool)
    if missing == 'exclude':
        return Z_all[pub_mask]
    Z = Z_all.copy()
    if missing == 'zero_fill':
        Z[~pub_mask] = 0.0
    elif missing == 'mean_impute':
        col = np.nanmean(Z_all[pub_mask], axis=0)
        Z[~pub_mask] = col
    else:
        raise ValueError(f'未知的缺失处理方式: {missing}')
    inactive = np.all(~np.isfinite(Z_all), axis=0)   # 无效指标列保持 \bot
    Z[:, inactive] = np.nan
    return Z


# --------------------------------------------------------------------------
# 3.3.2(1) 全部指标的熵权法
# --------------------------------------------------------------------------
def entropy_weights(Z, active):
    """信息熵 e_k = -(1/ln n) sum_r p_rk ln p_rk，权重 w_k^E ∝ 1 - e_k。"""
    w = np.zeros(K)
    Za = np.asarray(Z, dtype=float)[:, active]
    n = Za.shape[0]
    m = int(active.sum())
    if m == 0:
        return w
    if n < 2:                                  # 无法形成熵，退化为均匀权重
        w[active] = 1.0 / m
        return w
    colsum = Za.sum(axis=0)
    P = np.where(colsum > 0, Za / np.where(colsum > 0, colsum, 1.0), 1.0 / n)
    with np.errstate(divide='ignore', invalid='ignore'):
        plogp = np.where(P > 0, P * np.log(P), 0.0)   # 约定 0 ln 0 = 0
    e = -plogp.sum(axis=0) / np.log(n)
    d = 1.0 - np.clip(e, 0.0, 1.0)
    tot = d.sum()
    w[active] = d / tot if tot > 0 else 1.0 / m
    return w


# --------------------------------------------------------------------------
# 3.3.2(2) 全部指标的 CRITIC 法
# --------------------------------------------------------------------------
def critic_weights(Z, active):
    """C_k = sigma_k * sum_l (1 - rho_kl)；零方差指标信息量为 0，其 rho 记作 0。"""
    w = np.zeros(K)
    Za = np.asarray(Z, dtype=float)[:, active]
    n, m = Za.shape
    if m == 0:
        return w
    if n < 2:
        w[active] = 1.0 / m
        return w
    sigma = Za.std(axis=0, ddof=1)
    pos = sigma > 0
    rho = np.zeros((m, m))
    if pos.sum() >= 1:
        sub = Za[:, pos]
        cc = np.corrcoef(sub, rowvar=False)
        cc = np.atleast_2d(cc)
        rho[np.ix_(pos, pos)] = np.nan_to_num(cc, nan=0.0)
    conflict = (1.0 - rho).sum(axis=1)
    C = np.where(pos, sigma * conflict, 0.0)
    tot = C.sum()
    w[active] = C / tot if tot > 0 else 1.0 / m
    return w


# --------------------------------------------------------------------------
# 3.3.2(3) 指标层一次博弈论组合赋权
# --------------------------------------------------------------------------
def game_combine(weights):
    """输入 L 个同维权重向量，返回 (alpha, w_star)。

    A_pq = w^(p)T w^(q)，b_p = w^(p)T w^(p)；A 病态时用 Moore--Penrose 广义逆；
    对负解做非负投影后归一化，全零时退化为等权组合。
    """
    Wm = np.asarray(weights, dtype=float)          # (L, K)
    L = Wm.shape[0]
    A = Wm @ Wm.T
    b = np.einsum('pk,pk->p', Wm, Wm)
    try:
        cond = np.linalg.cond(A)
    except np.linalg.LinAlgError:
        cond = np.inf
    if np.isfinite(cond) and cond < COND_MAX:
        alpha_t = np.linalg.solve(A, b)
    else:
        alpha_t = np.linalg.pinv(A) @ b
    alpha_bar = np.maximum(alpha_t, 0.0)
    s = alpha_bar.sum()
    alpha = alpha_bar / s if s > 0 else np.full(L, 1.0 / L)
    w_star = alpha @ Wm
    tot = w_star.sum()
    if tot > 0:                                    # 数值层面重新归一，理论上已为 1
        w_star = w_star / tot
    return alpha, w_star


ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 21), 6)


@dataclass
class CalibRecords:
    """标定组合系数所用的历史执行记录（取自训练窗口）。

    X/pub 为某一训练时刻的原始指标矩阵与静态公开掩码；tasks 为标定请求集；
    T[i, j] 为请求 j 在节点 i 上的实测完成时间（不可行或无记录处为 inf/nan）。
    observed 显式标记日志中实际执行的记录；未观测反事实不参与标定。
    propensity 是行为策略产生该观测的包含概率；ipw=True 时仅作为逆倾向敏感性口径，
    对增益使用截断并自归一化，不将其解释为无偏的完整反事实恢复。
    与测试时刻、评价请求集均不重叠，因此以此标定 alpha 不构成自我验证。
    """
    X: np.ndarray
    pub: np.ndarray
    tasks: tuple
    T: np.ndarray
    observed: object = None
    propensity: object = None
    ipw: bool = False


def _decision_targets(rec, ell, u, active, match_mode='asymmetric', min_cand=3):
    """预计算与 alpha 无关的量：候选集、真值增益、需求匹配得分、beta。

    alpha 只经由 w -> s 影响排序，而候选集、theta、m_ij 与权重无关，
    因此这些量在整条 alpha 网格上只算一次。
    """
    pub = np.asarray(rec.pub, dtype=bool)
    Z = normalize(rec.X, ell, u, active=active)
    Z[~pub] = np.nan
    T = np.asarray(rec.T, dtype=float)
    observed = (np.ones_like(T, dtype=bool) if rec.observed is None
                else np.asarray(rec.observed, dtype=bool))
    propensity = (np.ones_like(T, dtype=float) if rec.propensity is None
                  else np.asarray(rec.propensity, dtype=float))
    items = []
    for j, task in enumerate(rec.tasks):
        cand = feasible_mask(rec.X, task, pub)
        if int(cand.sum()) < min_cand:
            continue
        logged = cand & np.isfinite(T[:, j]) & observed[:, j]
        if int(logged.sum()) < min_cand:
            continue
        Tc = T[logged, j]
        tmin = float(Tc.min())
        g = tmin / Tc
        if rec.ipw:
            p = np.clip(propensity[logged, j], 0.1, 1.0)
            g = g / p
            g = g / max(float(g.max()), 1e-12)
        theta = demand_anchor(task, ell, u, active=active)
        m = match_score(Z, theta, task, active, mode=match_mode)[logged]
        items.append((logged, g, m, float(task.beta)))
    return Z, items


def weight_quality(W, rec, ell, u, active, ideal='frozen', k=5,
                   match_mode='asymmetric', targets=None,
                   distance='linear'):
    """一组候选权重向量在记录 rec 上的决策质量 J：逐请求 NDCG@k 的均值。

    真值增益 g_ij = T_j^min / T_ij，排序用与线上完全一致的
    U_ij = beta_j s_i + (1 - beta_j) m_ij。权重只经由 s 影响排序，
    候选集、theta、m_ij 与权重无关，故 targets 只算一次即可在整组权重上复用。
    """
    if targets is None:
        targets = _decision_targets(rec, ell, u, active, match_mode=match_mode)
    Z, items = targets
    W = np.atleast_2d(np.asarray(W, dtype=float))
    J = np.full(W.shape[0], np.nan)
    if not items:
        return J
    for i, w in enumerate(W):
        tot = w.sum()
        if tot <= 0:
            continue
        s = topsis(Z, w / tot, active, ideal=ideal, distance=distance)
        vals = np.array([st.ndcg_at_k(g, b * s[cand] + (1.0 - b) * m, k)
                         for cand, g, m, b in items], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            J[i] = float(vals.mean())
    return J


def alpha_quality_curve(w_a, w_b, rec, ell, u, active, ideal='frozen',
                        grid=ALPHA_GRID, k=5, match_mode='asymmetric',
                        distance='linear'):
    """决策质量曲线 J(alpha)，w(alpha) = alpha w_a + (1 - alpha) w_b 后归一化。

    J(alpha) = 标定集上逐请求 NDCG@k 的均值，真值增益 g_ij = T_j^min / T_ij。
    选 NDCG@k 而非命中率：决策虽然只发生在榜首，但 top-1 指标在 alpha 上几乎处处
    是阶梯函数，标定方差远大于榜首加权的 NDCG@k，容易过拟合到个别请求。
    """
    grid = np.asarray(grid, dtype=float)
    w_a = np.asarray(w_a, dtype=float)
    w_b = np.asarray(w_b, dtype=float)
    W = grid[:, None] * w_a[None, :] + (1.0 - grid)[:, None] * w_b[None, :]
    J = weight_quality(W, rec, ell, u, active, ideal=ideal, k=k,
                       match_mode=match_mode, distance=distance)
    return grid, J


def _smooth3(J):
    """对 J 做三点滑动平均（忽略 nan）：抑制标定噪声造成的单点尖峰。"""
    J = np.asarray(J, dtype=float)
    ok = np.isfinite(J).astype(float)
    v = np.where(np.isfinite(J), J, 0.0)
    kern = np.ones(3)
    num = np.convolve(v, kern, mode='same')
    den = np.convolve(ok, kern, mode='same')
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def pick_alpha(grid, J, tol=1e-12, default=0.5, smooth=True):
    """取最优平台的中位点并落回网格：J 常有平台，取端点会放大标定噪声。

    smooth=True 时先做三点平滑再取最大。J 由有限个请求估计，单点尖峰常见；
    平滑与否的取舍不靠主观判断，而由测试集上的 oracle 间隙（见实验 C）裁定。
    """
    grid = np.asarray(grid, dtype=float)
    Js = _smooth3(J) if smooth else np.asarray(J, dtype=float)
    ok = np.isfinite(Js)
    if not ok.any():
        return float(default)
    best = Js[ok].max()
    plateau = grid[ok][Js[ok] >= best - tol]
    mid = float(np.median(plateau))
    return float(grid[int(np.argmin(np.abs(grid - mid)))])


# --------------------------------------------------------------------------
# 3.3.2(4) 的检验：维度配比 (W_C, W_N, W_S) 能否由历史决策质量恢复
# --------------------------------------------------------------------------
DIM_NAMES = tuple(DIMS)           # ('C', 'N', 'S')
DIM_STEP = 0.05                   # 维度配比单纯形的网格步长


def simplex_grid(step=DIM_STEP, dim=len(DIM_NAMES)):
    """单纯形格点：所有非负、和为 1 且落在 step 网格上的配比，形状 (P, dim)。"""
    n = int(round(1.0 / float(step)))
    pts = []

    def walk(prefix, left, slots):
        if slots == 1:
            pts.append(prefix + [left])
            return
        for v in range(left + 1):
            walk(prefix + [v], left - v, slots - 1)

    walk([], n, int(dim))
    return np.asarray(pts, dtype=float) / n


def reshape_dim_weights(w_base, Wg, active):
    """把基权重的维度块重标定到给定配比 W_g，维度内相对比例保持不变。

    维度内比例仍来自 3.3.2(1)--(3) 的客观赋权，只有维度间比例由外部给定，
    因此这一族权重恰好是"除维度配比外与第三章完全相同"的对照。
    基权重在某维度上整块为 0 时，该维度内退化为均分。
    """
    w_base = np.asarray(w_base, dtype=float)
    Wg = np.asarray(Wg, dtype=float)
    w = np.zeros(K)
    for gi, g in enumerate(DIM_NAMES):
        idx = [IDX[nm] for nm in DIMS[g] if active[IDX[nm]]]
        if not idx or Wg[gi] <= 0:
            continue
        blk = np.nan_to_num(w_base[idx], nan=0.0)
        tot = float(blk.sum())
        w[idx] = Wg[gi] * (blk / tot if tot > 0 else 1.0 / len(idx))
    tot = w.sum()
    return w / tot if tot > 0 else w


def dim_profile_search(w_base, rec, ell, u, active, step=DIM_STEP, ideal='frozen',
                       k=5, match_mode='asymmetric', distance='linear'):
    """在维度配比单纯形上按决策质量搜索，返回 (profiles (P, 3), J (P,))。

    只改维度间配比、不改维度内相对比例，因此这条搜索恰好隔离 3.3.2(4) 的维度贡献
    这一自由度：J 的最大值点即"这一需求分布本应给出的维度配比"。用测试时刻的真实
    完成时间搜出的点是目标（oracle），用训练窗口的历史记录搜出的点是可实施的赋权。
    """
    profs = simplex_grid(step)
    targets = _decision_targets(rec, ell, u, active, match_mode=match_mode)
    W = np.array([reshape_dim_weights(w_base, p, active) for p in profs])
    J = weight_quality(W, rec, ell, u, active, ideal=ideal, k=k,
                       match_mode=match_mode, targets=targets,
                       distance=distance)
    return profs, J


def pick_dim_profile(profs, J, tol=1e-9, default=None):
    """取最优平台的重心：NDCG 在权重上分段常值，取单个端点会放大标定噪声。"""
    J = np.asarray(J, dtype=float)
    ok = np.isfinite(J)
    if not ok.any():
        d = np.full(len(DIM_NAMES), 1.0 / len(DIM_NAMES)) if default is None else default
        return np.asarray(d, dtype=float)
    sel = ok & (J >= J[ok].max() - tol)
    return np.asarray(profs, dtype=float)[sel].mean(axis=0)


SUBJECTIVE_DIM = {'C': 0.4, 'N': 0.3, 'S': 0.3}   # 专家主观赋权对照


def subjective_weights(Z, active):
    """对照：固定专家权重，维度间 0.4/0.3/0.3，维度内均分，再在 K^circ 上归一化。"""
    w = np.zeros(K)
    for g, names in DIMS.items():
        idx = [IDX[nm] for nm in names if active[IDX[nm]]]
        if idx:
            w[idx] = SUBJECTIVE_DIM[g] / len(idx)
    tot = w.sum()
    return w / tot if tot > 0 else w


def hierarchical_game_weights(Z, active):
    """对照：二级层次赋权（先维度内熵权+CRITIC+博弈，再维度间同法聚合）。

    与第三章“一次博弈组合”的区别在于相关系数矩阵只在维度内部计算，
    因此无法识别跨维度的指标冗余。
    """
    Za = np.asarray(Z, dtype=float)
    inner = np.zeros(K)
    comp, dims_used = [], []
    for g, names in DIMS.items():
        idx = np.array([IDX[nm] for nm in names if active[IDX[nm]]], dtype=int)
        if idx.size == 0:
            continue
        sub_active = np.zeros(K, dtype=bool)
        sub_active[idx] = True
        we = entropy_weights(Za, sub_active)[idx]
        wc = critic_weights(Za, sub_active)[idx]
        we = we / we.sum() if we.sum() > 0 else np.full(idx.size, 1.0 / idx.size)
        wc = wc / wc.sum() if wc.sum() > 0 else np.full(idx.size, 1.0 / idx.size)
        _, wg = game_combine([we, wc])
        inner[idx] = wg
        comp.append(Za[:, idx] @ wg)               # 维度综合得分列
        dims_used.append(idx)
    if not comp:
        return np.zeros(K)
    Y = np.column_stack(comp)
    ya = np.ones(Y.shape[1], dtype=bool)
    ye = _weights_on(Y, ya, entropy_weights)
    yc = _weights_on(Y, ya, critic_weights)
    _, Wg = game_combine([ye, yc])
    w = np.zeros(K)
    for wg_dim, idx in zip(Wg, dims_used):
        w[idx] = wg_dim * inner[idx]
    tot = w.sum()
    return w / tot if tot > 0 else w


def _weights_on(Y, active_y, fn):
    """在任意宽度矩阵上复用 entropy/critic 实现（内部按 K 维补齐）。"""
    m = Y.shape[1]
    pad = np.full((Y.shape[0], K), np.nan)
    pad[:, :m] = Y
    act = np.zeros(K, dtype=bool)
    act[:m] = active_y
    return fn(pad, act)[:m]


def equal_weights(Z, active):
    w = np.zeros(K)
    m = int(active.sum())
    if m:
        w[active] = 1.0 / m
    return w


def compute_weights(Z, active, method='game'):
    """统一的赋权入口，返回 (w, info)。info 记录组合系数等中间量。"""
    if method == 'equal':
        return equal_weights(Z, active), {}
    if method == 'entropy':
        return entropy_weights(Z, active), {}
    if method == 'critic':
        return critic_weights(Z, active), {}
    if method == 'subjective':
        return subjective_weights(Z, active), {}
    if method == 'hier_game':
        return hierarchical_game_weights(Z, active), {}
    if method == 'game':                            # 第三章方法：熵权 + CRITIC 两方博弈
        we = entropy_weights(Z, active)
        wc = critic_weights(Z, active)
        alpha, w = game_combine([we, wc])
        return w, {'alpha_E': alpha[0], 'alpha_C': alpha[1], 'alpha': alpha,
                   'w_E': we, 'w_C': wc}
    if method == 'game3':                           # 三方博弈：熵权 + CRITIC + 专家主观
        we = entropy_weights(Z, active)
        wc = critic_weights(Z, active)
        ws = subjective_weights(Z, active)
        alpha, w = game_combine([we, wc, ws])
        return w, {'alpha_E': alpha[0], 'alpha_C': alpha[1], 'alpha_S': alpha[2],
                   'alpha': alpha}
    if method == 'game_norm':                       # 变体：先把基权重单位化再博弈
        we = entropy_weights(Z, active)
        wc = critic_weights(Z, active)
        nrm = [v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v for v in (we, wc)]
        alpha, _ = game_combine(nrm)
        w = alpha[0] * we + alpha[1] * wc
        tot = w.sum()
        return (w / tot if tot > 0 else w), {'alpha_E': alpha[0], 'alpha_C': alpha[1],
                                             'alpha': alpha}
    if method == 'mean_combine':                    # 对照：简单算术平均组合
        we = entropy_weights(Z, active)
        wc = critic_weights(Z, active)
        w = 0.5 * (we + wc)
        tot = w.sum()
        return (w / tot if tot > 0 else w), {'alpha_E': 0.5, 'alpha_C': 0.5}
    if method in ('game_dq', 'dq_dim'):              # 需要参考空间与历史记录
        raise ValueError(f"'{method}' 只能经由 Pipeline 使用（需要 ell/u 与 calib）")
    raise ValueError(f'未知的赋权方法: {method}')


# --------------------------------------------------------------------------
# 3.3.2(5) TOPSIS 综合评分（frozen = 冻结参考空间，snapshot = 经典动态理想点）
# --------------------------------------------------------------------------
def topsis(Z, w, active, ideal='frozen', distance='linear'):
    Z = np.asarray(Z, dtype=float)
    if distance == 'linear':
        wd = w[active]
    elif distance == 'sqrt':
        # Sensitivity variant: Euclidean distance with sqrt(w) has linear
        # squared-distance influence rather than the w^2 influence of v=wz.
        wd = np.sqrt(np.maximum(w[active], 0.0))
    else:
        raise ValueError(f'未知的距离权重变换: {distance}')
    V = Z[:, active] * wd
    if ideal == 'frozen':
        v_plus = wd.copy()
        v_minus = np.zeros(int(active.sum()))
    elif ideal == 'snapshot':
        if not np.any(np.isfinite(V)):
            return np.full(Z.shape[0], np.nan)
        v_plus = np.nanmax(V, axis=0)
        v_minus = np.nanmin(V, axis=0)
    else:
        raise ValueError(f'未知的参考空间: {ideal}')
    d_plus = np.sqrt(((V - v_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - v_minus) ** 2).sum(axis=1))
    denom = d_plus + d_minus
    s = np.where(denom > 0, d_minus / np.where(denom > 0, denom, 1.0), 0.5)
    s = np.where(np.isfinite(denom), s, np.nan)      # 非公开节点保持 \bot
    return s


# --------------------------------------------------------------------------
# 3.3.2(4) 维度贡献分析
# --------------------------------------------------------------------------
def dim_weights(w, active=None):
    """W_g = sum_{k in K_g^circ} w_k^*，满足 W_C + W_N + W_S = 1。"""
    out = {}
    for g, names in DIMS.items():
        idx = [IDX[nm] for nm in names]
        out[g] = float(np.nansum(w[idx]))
    return out


def dim_scores(Z, w, active):
    """条件维度得分 q_ig；W_g = 0 时记为 \bot（np.nan），仅用于结果分析。"""
    Wg = dim_weights(w)
    out = np.full((Z.shape[0], len(DIMS)), np.nan)
    for j, (g, names) in enumerate(DIMS.items()):
        idx = [IDX[nm] for nm in names if active[IDX[nm]]]
        if not idx or Wg[g] <= 0:
            continue
        out[:, j] = (Z[:, idx] * w[idx]).sum(axis=1) / Wg[g]
    return out, Wg


# --------------------------------------------------------------------------
# 3.2.1(4) 硬可行性
# --------------------------------------------------------------------------
def feasible_mask(X, task, pub_mask=None):
    """公式 1_{ij}^{feas}：公开 + 类型兼容 + 各硬约束同时满足。"""
    X = np.asarray(X, dtype=float)
    kplus, kminus = hard_requirements(task)
    ok = np.ones(X.shape[0], dtype=bool)
    for name, dmin in kplus.items():
        ok &= X[:, IDX[name]] >= dmin
    for name, dmax in kminus.items():
        ok &= X[:, IDX[name]] <= dmax
    ok &= compatible_mask(X, task)
    if pub_mask is not None:
        ok &= np.asarray(pub_mask, dtype=bool)
    return ok


# --------------------------------------------------------------------------
# 3.3.2(6) 需求锚点与非对称匹配
# --------------------------------------------------------------------------
def demand_levels(task, capacity_factor=CAPACITY_SOFT_FACTOR):
    """任务在各指标上的原始单位需求水平 d_jk^min（K_j^+ 全为效益型指标）。

    容量类指标的软服务目标高于硬可行门槛；速率类指标取“该阶段在 DEADLINE_SHARE
    比例的截止时间内完成所需的最低速率”，从而与任务的物理量纲一致，而不是人为设定。
    """
    D = max(task.deadline, 1e-9)
    share = DEADLINE_SHARE * D
    # Hard feasibility uses h_min; the soft anchor is a higher service target.
    # Keeping these distinct avoids the degenerate under-supply term that would
    # result from reusing the same threshold in both stages.
    lv = {'m_av': capacity_factor * task.mem_req,
          'd_av': capacity_factor * task.disk_req}
    for name, work in (('c_cpu', task.work_cpu), ('c_gpu', task.work_gpu),
                       ('c_npu', task.work_npu)):
        if work > 0:
            lv[name] = work / (0.5 * D)
    moved = task.bits_in + task.bits_out
    if moved > 0:
        lv['b_av'] = moved / share
        lv['q_net'] = moved / share
    if task.io_mb > 0:
        lv['q_io'] = task.io_mb / share
    if task.mem_traffic > 0:
        lv['q_mem'] = task.mem_traffic / share
    return lv


def demand_anchor(task, ell, u, dirs=DIRECTIONS, active=None,
                  capacity_factor=CAPACITY_SOFT_FACTOR):
    """公式 theta_jk：任务需求用与节点指标完全相同的固定边界归一化。"""
    if active is None:
        active = u > ell
    theta = np.full(K, np.nan)
    span = np.where(active, u - ell, np.nan)
    for name, level in demand_levels(task, capacity_factor=capacity_factor).items():
        k = IDX[name]
        if not active[k]:
            continue
        if dirs[k] > 0:
            theta[k] = np.clip((level - ell[k]) / span[k], 0.0, 1.0)
        else:
            theta[k] = np.clip((u[k] - level) / span[k], 0.0, 1.0)
    return theta


def match_score(Z, theta, task, active, mode='asymmetric', eps=EPS_THETA,
                lam_plus=None, lam_minus=None):
    """非对称匹配损失 L_ij 与匹配得分 m_ij = 1 - clip(L_ij)。

    mode='asymmetric' 第三章做法，lambda^- > lambda^+；
    mode='symmetric'  对照，欠供与过供同权（取二者均值）；
    mode='under_only' 对照，只惩罚欠供。

    lam_plus / lam_minus 给出标量时用它覆盖任务自带的惩罚系数（3.3.3 的系数扫描用），
    覆盖先于 mode 生效；lam_plus=0 与 mode='under_only' 等价，可用于交叉验证。
    """
    Z = np.asarray(Z, dtype=float)
    keys = [nm for nm in task.omega
            if active[IDX[nm]] and np.isfinite(theta[IDX[nm]])]
    if not keys:
        return np.full(Z.shape[0], np.nan)
    wsum = sum(task.omega[nm] for nm in keys)
    L = np.zeros(Z.shape[0])
    for nm in keys:
        k = IDX[nm]
        th = theta[k]
        z = Z[:, k]
        d_minus = np.maximum(th - z, 0.0)
        d_plus = np.maximum(z - th, 0.0)
        lm = task.lam_minus[nm] if lam_minus is None else float(lam_minus)
        lp = task.lam_plus[nm] if lam_plus is None else float(lam_plus)
        if mode == 'symmetric':
            lm = lp = 0.5 * (lm + lp)
        elif mode == 'under_only':
            lp = 0.0
        elif mode != 'asymmetric':
            raise ValueError(f'未知的匹配模式: {mode}')
        loss = (lm * d_minus / max(th, eps)
                + lp * d_plus / max(1.0 - th, eps))
        L += (task.omega[nm] / wsum) * loss
    return 1.0 - np.clip(L, 0.0, 1.0)


def rank_utility(s, m, beta):
    """U_ij = beta * s_i + (1 - beta) * m_ij。"""
    return beta * np.asarray(s, dtype=float) + (1.0 - beta) * np.asarray(m, dtype=float)


def supply_gap(Z, theta, task, active, i):
    """节点 i 相对需求锚点 theta 的 omega 加权欠供量与过供量。

    与 L_ij 用同一套 omega 和同一组指标，但不带 lambda：只描述"缺了多少 / 多占了多少"，
    因此可以用来评价 lambda^+ 的取值而不是被它定义。返回 (under, over)，量纲同 z。
    """
    Z = np.asarray(Z, dtype=float)
    keys = [nm for nm in task.omega
            if active[IDX[nm]] and np.isfinite(theta[IDX[nm]])
            and np.isfinite(Z[i, IDX[nm]])]
    if not keys:
        return np.nan, np.nan
    wsum = sum(task.omega[nm] for nm in keys)
    under = over = 0.0
    for nm in keys:
        k = IDX[nm]
        r = task.omega[nm] / wsum
        under += r * max(theta[k] - Z[i, k], 0.0)
        over += r * max(Z[i, k] - theta[k], 0.0)
    return float(under), float(over)


# --------------------------------------------------------------------------
# 完整度量流水线：便于实验一逐项替换成对照变体
# --------------------------------------------------------------------------
@dataclass
class Pipeline:
    """一条可配置的度量流水线。

    第三章方法 = Pipeline('game', 'exclude', bounds='frozen', ideal='frozen')；
    经典逐快照 EWM/CRITIC--TOPSIS = bounds='snapshot', ideal='snapshot'。
    """
    weight: str = 'game'
    missing: str = 'exclude'
    bounds: str = 'frozen'          # 'frozen' 训练期冻结 | 'snapshot' 每快照重算
    ideal: str = 'frozen'           # 'frozen' v+=w, v-=0 | 'snapshot' 样本极值
    distance: str = 'linear'        # 'linear' 原式 v=wz | 'sqrt' 敏感性分析
    bounds_mode: str = 'quantile'   # 'quantile' | 'minmax'
    given_bounds: tuple = field(default=None, repr=False)  # 平台声明的工程边界 (ell, u)
    calib: object = field(default=None, repr=False)        # 'game_dq'/'dq_dim' 的历史执行记录
    dim_step: float = DIM_STEP                             # 'dq_dim' 的维度配比网格步长
    label: str = ''
    ell: np.ndarray = field(default=None, repr=False)
    u: np.ndarray = field(default=None, repr=False)
    active: np.ndarray = field(default=None, repr=False)
    w: np.ndarray = field(default=None, repr=False)
    info: dict = field(default_factory=dict, repr=False)

    def name(self):
        return self.label or f'{self.weight}/{self.missing}/{self.bounds}/{self.ideal}'

    def _weights(self, Z_tr, ell, u, active):
        """赋权入口；'game_dq'/'dq_dim' 需要参考空间与历史记录，故不放在 compute_weights 内。"""
        if self.weight not in ('game_dq', 'dq_dim'):
            return compute_weights(Z_tr, active, self.weight)
        if self.calib is None:
            raise RuntimeError('weight=%r 必须提供标定记录 calib' % self.weight)
        if self.weight == 'game_dq':                # 组合系数由标定集决策质量选出
            we = entropy_weights(Z_tr, active)
            wc = critic_weights(Z_tr, active)
            grid, J = alpha_quality_curve(we, wc, self.calib, ell, u, active,
                                          ideal=self.ideal, distance=self.distance)
            alpha = pick_alpha(grid, J)
            w = alpha * we + (1.0 - alpha) * wc
            tot = w.sum()
            return (w / tot if tot > 0 else w), {
                'alpha_E': alpha, 'alpha_C': 1.0 - alpha,
                'alpha': np.array([alpha, 1.0 - alpha]),
                'w_E': we, 'w_C': wc, 'grid': grid, 'J_cal': J}
        # 'dq_dim'：维度内比例沿用第三章的一次博弈组合，维度间配比由标定集决策质量选出
        w_base, base_info = compute_weights(Z_tr, active, 'game')
        profs, J = dim_profile_search(w_base, self.calib, ell, u, active,
                                      step=self.dim_step, ideal=self.ideal,
                                      distance=self.distance)
        Wg = pick_dim_profile(profs, J,
                             default=[dim_weights(w_base)[g] for g in DIM_NAMES])
        return reshape_dim_weights(w_base, Wg, active), {
            **base_info, 'w_base': w_base, 'W_target': Wg, 'J_dim': J}

    def fit(self, X_tr, pub_tr):
        """只使用训练窗口中的公开节点记录确定边界与权重（随后冻结）。"""
        X_tr = np.asarray(X_tr, dtype=float)
        pub_tr = np.asarray(pub_tr, dtype=bool)
        if self.given_bounds is not None:           # 工程可行边界：与观测样本无关
            self.ell = np.asarray(self.given_bounds[0], dtype=float)
            self.u = np.asarray(self.given_bounds[1], dtype=float)
            self.active = self.u > self.ell
        else:
            self.ell, self.u, self.active = fit_bounds(X_tr[pub_tr], mode=self.bounds_mode)
        Z_all = normalize(X_tr, self.ell, self.u, active=self.active)
        Z_tr = build_train_matrix(Z_all, pub_tr, self.missing)
        self.w, self.info = self._weights(Z_tr, self.ell, self.u, self.active)
        return self

    def score(self, X, pub):
        """输出公开节点的综合得分，非公开节点为 np.nan（\bot）。"""
        X = np.asarray(X, dtype=float)
        pub = np.asarray(pub, dtype=bool)
        if self.bounds == 'snapshot':               # 经典做法：参考空间随当前样本漂移
            ell, u, active = fit_bounds(X[pub], mode=self.bounds_mode)
            Z_all = normalize(X, ell, u, active=active)
            Z_tr = build_train_matrix(Z_all, pub, self.missing)
            w, info = self._weights(Z_tr, ell, u, active)
        else:
            if self.w is None:
                raise RuntimeError('冻结参考空间的流水线必须先 fit')
            ell, u, active, w, info = self.ell, self.u, self.active, self.w, self.info
            Z_all = normalize(X, ell, u, active=active)
        Z = Z_all.copy()
        Z[~pub] = np.nan                            # 非公开节点不进入观测集合
        if int(np.sum(active)) == 0:                # K^circ = 空集，综合评分记为 \bot
            s = np.full(X.shape[0], np.nan)
        else:
            s = topsis(Z, w, active, ideal=self.ideal, distance=self.distance)
            s[~pub] = np.nan
        return {'s': s, 'Z': Z, 'w': w, 'active': active,
                'ell': ell, 'u': u, 'info': info,
                'ideal': self.ideal, 'distance': self.distance}


def select_node(out, X, pub, task, rule='utility', match_mode='asymmetric',
                beta=None, rng=None, indicator=None, lam_plus=None, lam_minus=None,
                anchor_scale=CAPACITY_SOFT_FACTOR):
    """在硬可行候选集合上按给定规则选出 i^*，候选集为空返回 -1。

    rule: 'utility'    U_ij = beta s_i + (1-beta) m_ij（第三章）
          'score_only' 只用综合得分 s_i（beta = 1）
          'match_only' 只用需求匹配 m_ij（beta = 0）
          'random'     可行集内随机
          'indicator'  单指标贪心（indicator 指定名称，如 'c_cpu'）
    lam_plus / lam_minus 覆盖任务自带的惩罚系数，见 match_score。
    """
    cand = feasible_mask(X, task, pub)
    if not cand.any():
        return -1, cand, None
    theta = demand_anchor(task, out['ell'], out['u'], active=out['active'],
                          capacity_factor=anchor_scale)
    m = match_score(out['Z'], theta, task, out['active'], mode=match_mode,
                    lam_plus=lam_plus, lam_minus=lam_minus)
    b = task.beta if beta is None else beta
    if rule == 'utility':
        u = rank_utility(out['s'], m, b)
    elif rule == 'score_only':
        u = np.asarray(out['s'], dtype=float)
    elif rule == 'match_only':
        u = np.asarray(m, dtype=float)
    elif rule == 'random':
        u = (rng or np.random.default_rng(0)).random(X.shape[0])
    elif rule == 'indicator':
        u = np.asarray(X, dtype=float)[:, IDX[indicator]]
    else:
        raise ValueError(f'未知的排序规则: {rule}')
    u = np.where(cand & np.isfinite(u), u, -np.inf)
    if not np.isfinite(u).any():
        return -1, cand, m
    return int(np.argmax(u)), cand, m


if __name__ == '__main__':
    import scenario as sc

    rng = np.random.default_rng(2026)
    X_tr, meta_tr = sc.generate_nodes(400, rng, heterogeneity=1.0, redundancy=0.3)
    pub_tr = sc.public_mask(meta_tr, rng, ratio=0.5, mode='attribute')
    tasks = sc.generate_tasks(20, rng)

    pipe = Pipeline(weight='game', label='proposed').fit(X_tr, pub_tr)
    out = pipe.score(X_tr, pub_tr)
    w = out['w']
    print('active indicators :', [n for n, a in zip(INDICATORS, out['active']) if a])
    print('alpha_E, alpha_C  : %.4f %.4f' % (pipe.info['alpha_E'], pipe.info['alpha_C']))
    print('w*                :', np.round(w, 4).tolist())
    print('sum w*            : %.12f' % w.sum())
    print('W_g               :', {g: round(v, 4) for g, v in dim_weights(w).items()})
    s = out['s']
    print('public nodes      : %d / %d' % (pub_tr.sum(), len(pub_tr)))
    print('s range (public)  : %.4f .. %.4f, nan on private: %s'
          % (np.nanmin(s), np.nanmax(s), bool(np.all(np.isnan(s[~pub_tr])))))

    # 冻结参考空间的可比性：删掉一半公开节点后，留存节点得分必须完全不变
    keep = pub_tr.copy()
    idx_pub = np.flatnonzero(pub_tr)
    keep[idx_pub[: len(idx_pub) // 2]] = False
    s2 = pipe.score(X_tr, keep)['s']
    drift = np.nanmax(np.abs(s2[keep] - s[keep]))
    print('frozen drift      : %.3e (应为 0)' % drift)

    classic = Pipeline(weight='game', bounds='snapshot', ideal='snapshot',
                       bounds_mode='minmax', label='classic')
    d1 = classic.score(X_tr, pub_tr)['s']
    d2 = classic.score(X_tr, keep)['s']
    print('classic drift     : %.3e (应显著大于 0)'
          % np.nanmax(np.abs(d2[keep] - d1[keep])))

    t = tasks[0]
    i_star, cand, m = select_node(out, X_tr, pub_tr, t)
    print('task profile      : %s, 候选 %d 个, i* = %d, m=%.4f, s=%.4f'
          % (t.accel_class, int(cand.sum()), i_star,
             float(m[i_star]), float(s[i_star])))
    print('true_time at i*   : %.2f s (deadline %.0f s)'
          % (sc.true_time(X_tr[i_star], t), t.deadline))
