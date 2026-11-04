"""实验一：局部感知条件下多维算力度量方案的可证伪评价。

对应第三章的五项可检验主张：
  A  固定归一化边界 + 冻结正负理想点 -> 跨调度主体、跨时刻的得分可比性与秩稳定性
  B  非公开节点记为 \\bot 而非 0     -> 权重与排序不被伪造的零值污染
  C  全部指标上的一次博弈组合赋权   -> 检验组合是否角点退化及是否优于单一赋权
     附：组合系数 alpha 由接近性一阶条件改为以历史决策质量标定（arm = game_dq），
     以检验“组合”这一步本身是否带来增益，而不只是复现某个单一赋权
  D  需求锚定的欠供--过供非对称匹配 -> 评价完成时间、资源占用和队列指标的 Pareto 权衡
     附：lambda^+ 扫描，检验 3.3.3 的 lambda^+ ~ U(0.2,0.6) 凭什么这么取；
     竞争比只看本任务的完成时间，会系统性偏向 lambda^+ = 0，故同时记录选中节点的
     过供量 over（lambda^+ 真正要压的量）
  E  边界、复杂度与多 seed 敏感性    -> 检验噪声、距离、软锚点和日志选择偏差
  F  维度贡献分析的可恢复性         -> 需求分布按维度倾斜时，客观赋权给不出应有的维度
     配比（其 W_g 与需求分布无关），需求信息只能由 3.3.2(6) 的匹配项或由历史决策
     质量标定的维度配比（arm = dq_dim）承载

评价基准是 scenario.py 中与任何赋权公式无关的物理性能模型（真实完成时间），
因此“方法更好”是可被推翻的结论，而不是同一公式的自我验证。

    CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1 --exp all --trials 30
"""

import argparse
import csv
import os
import time

import numpy as np

from . import core
from . import scenario as sc
from . import stats as st
from .scenario import IDX, INDICATORS

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'archive', 'pilot')

# 平台声明的工程可行边界（与任何观测样本无关，用于跨主体可比的冻结参考空间）
# 取值来自平台对各类节点规格的公开声明，覆盖当前设备形态的可行区间。
ENG_UPPER = np.array([15.0, 400.0, 150.0, 5.0e10, 5.0e10, 12000.0,
                      1200.0, 1500.0, 120000.0])
ENG_LOWER = np.zeros(9)
ENG_BOUNDS = (ENG_LOWER, ENG_UPPER)

CONSUMABLE = [IDX[n] for n in ('c_cpu', 'c_gpu', 'c_npu', 'b_av', 'q_net', 'm_av', 'd_av')]
RATE = [IDX[n] for n in ('q_io', 'q_mem')]


def base_sigma(args):
    """实验 A/B/D/E 只跑单一离散度档；'both' 只对实验 C 有意义。"""
    return 'uniform' if args.sigma == 'both' else args.sigma


def perturb(X, rng, load=0.35):
    """把节点标称容量映射为某一时刻的可用容量：资源状态随负载变化，公开状态不变。"""
    Y = np.asarray(X, dtype=float).copy()
    Y[:, CONSUMABLE] *= 1.0 - load * rng.random((Y.shape[0], len(CONSUMABLE)))
    Y[:, RATE] *= 1.0 - 0.15 * load * rng.random((Y.shape[0], len(RATE)))
    Y[:, IDX['q_net']] = np.minimum(Y[:, IDX['q_net']], Y[:, IDX['b_av']])
    return Y


def behavior_log_records(X, visible, tasks, seed, explore=0.2, coverage=0.15,
                         ipw=False):
    """Generate sparse execution records from a biased legacy scheduler."""
    X = np.asarray(X, dtype=float)
    visible = np.asarray(visible, dtype=bool)
    if not 0.0 <= explore <= 1.0 or not 0.0 < coverage <= 1.0:
        raise ValueError('explore 必须在 [0,1]，coverage 必须在 (0,1]')
    T_full = sc.true_time_matrix(X, tasks)
    observed = np.zeros(T_full.shape, dtype=bool)
    propensity = np.zeros(T_full.shape, dtype=float)
    rng = np.random.default_rng(seed)
    Z_legacy = np.clip(X / np.where(ENG_UPPER > 0, ENG_UPPER, 1.0), 0.0, 1.0)
    for j, task in enumerate(tasks):
        ids = np.flatnonzero(core.feasible_mask(X, task, visible))
        if ids.size < 3:
            continue
        relevant = [IDX[name] for name in task.omega]
        legacy = Z_legacy[ids][:, relevant].mean(axis=1)
        span = float(np.ptp(legacy))
        scaled = (legacy - legacy.min()) / span if span > 0 else np.zeros(ids.size)
        exploit = np.exp(3.0 * scaled)
        exploit /= exploit.sum()
        q = (1.0 - explore) * exploit + explore / ids.size
        draws = max(5, int(np.ceil(coverage * ids.size)))
        picked = np.unique(rng.choice(ids, size=draws, replace=True, p=q))
        observed[picked, j] = True
        propensity[ids, j] = 1.0 - np.power(1.0 - q, draws)
    return core.CalibRecords(
        X=X, pub=visible, tasks=tuple(tasks),
        T=np.where(observed, T_full, np.nan), observed=observed,
        propensity=propensity, ipw=bool(ipw))


class Trial:
    """一次独立实验实例：全局节点总体、静态公开掩码、训练/测试快照与评价任务集。"""

    def __init__(self, seed, M=300, ratio=0.5, mask_mode='attribute',
                 heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=4,
                 j_eval=150, j_task=60, load=0.35, mix='mixed',
                 sigma_profile='uniform', j_cal=120):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.sigma_profile = sigma_profile
        self.X_base, self.meta = sc.generate_nodes(
            M, self.rng, heterogeneity=heterogeneity, redundancy=redundancy,
            sigma_profile=sigma_profile)
        self.pub = sc.public_mask(self.meta, self.rng, ratio=ratio, mode=mask_mode)
        self.snap_tr = [perturb(self.X_base, self.rng, load) for _ in range(n_tr)]
        self.snap_te = [perturb(self.X_base, self.rng, load) for _ in range(n_te)]
        self.X_tr = np.vstack(self.snap_tr)
        self.pub_tr = np.tile(self.pub, len(self.snap_tr))
        self.tasks_eval = sc.generate_tasks(j_eval, self.rng, mix=mix)
        self.tasks = sc.generate_tasks(j_task, self.rng, mix=mix)
        # 标定请求集：与评价请求集独立同分布地抽取，只允许在训练时刻上使用。
        # 放在最后抽取，使前面各量的随机流与未引入标定集时逐位一致。
        self.tasks_cal = sc.generate_tasks(j_cal, self.rng, mix=mix)

    def calib_records(self, which=0, pub=None, explore=0.2, coverage=0.15,
                      ipw=False):
        """训练窗口第 which 个时刻上的历史执行记录，供 weight='game_dq' 标定 alpha。

        pub 给出时用该调度主体自己的可见集（各主体自行标定），默认用平台级参考掩码。
        每个任务模板代表一组重复到达：旧策略偏向综合规格较高的节点，并以 explore
        概率探索；coverage 控制重复执行次数。日志只保留实际抽中节点的完成时间。
        """
        X = self.snap_tr[which]
        visible = self.pub if pub is None else np.asarray(pub, dtype=bool)
        log_seed = (self.seed + 700000 + 10000 * int(which)
                    + 10 * int(round(explore * 1000))
                    + int(round(coverage * 1000)))
        return behavior_log_records(X, visible, self.tasks_cal, log_seed,
                                    explore=explore, coverage=coverage, ipw=ipw)

    def truth(self, X):
        """公开节点上的真实通用算力（对全体节点返回，非公开位置为 nan）。"""
        cap = np.full(X.shape[0], np.nan)
        cap[self.pub] = sc.true_capability(X[self.pub], self.tasks_eval)
        return cap


def accuracy(s, cap, k=5):
    """得分向量对真实算力的排序精度（只在公开节点上计算）。

    参照量 cap = true_capability 是**对任务分布取平均**的通用算力，因此这里衡量的是
    “能否复现一个与具体需求无关的全局能力排序”。它是一个附属诊断量，不是 3.3 节的目标。
    """
    ok = np.isfinite(s) & np.isfinite(cap)
    a, b = np.asarray(s)[ok], np.asarray(cap)[ok]
    return {'rho': st.spearman(a, b), 'tau': st.kendall_tau(a, b),
            'ndcg5': st.ndcg_at_k(b, a, k), 'top5': st.topk_overlap(a, b, k)}


def cond_accuracy(out, X, pub, tasks, T_all, match_mode='asymmetric', beta=None, k=5,
                  anchor_scale=core.CAPACITY_SOFT_FACTOR):
    """需求条件下的排序精度：逐请求评价“给定这一请求该选谁”。

    对每个请求 j，只在硬可行的公开候选集合 C_j 上比较两个排序：
      真值增益 g_ij = T_j^min / T_ij，真不可行处记 0（与 true_capability 同一约定）；
      方法排序 U_ij = beta_j s_i + (1 - beta_j) m_ij，以及只用综合得分 s_i 的变体。
    再对请求取均值。与全局 rho 的差别只在参照量：全局 rho 问的是“通用能力排序”，
    这里问的是 3.3.2(6) 真正声称要解决的“需求锚定下的选择”。两者都报，差异本身即结论。

    rho_cond   端到端（综合得分 + 需求匹配）的条件排序精度
    rho_cond_s 只用综合得分的条件排序精度，用于隔离赋权/缺失处理的影响
    """
    s = np.asarray(out['s'], dtype=float)
    rho_u, rho_s, ndcg_u, top_u = [], [], [], []
    for j, task in enumerate(tasks):
        cand = core.feasible_mask(X, task, pub)
        if int(cand.sum()) < 3:
            continue
        Tc = T_all[cand, j]
        fin = np.isfinite(Tc)
        if int(fin.sum()) < 3:
            continue
        tmin = float(Tc[fin].min())
        g = np.where(fin, tmin / np.where(fin, Tc, 1.0), 0.0)
        theta = core.demand_anchor(task, out['ell'], out['u'], active=out['active'],
                                   capacity_factor=anchor_scale)
        m = core.match_score(out['Z'], theta, task, out['active'], mode=match_mode)
        b = task.beta if beta is None else beta
        u = core.rank_utility(s, m, b)[cand]
        rho_u.append(st.spearman(u, g))
        rho_s.append(st.spearman(s[cand], g))
        ndcg_u.append(st.ndcg_at_k(g, u, k))
        top_u.append(st.topk_overlap(u, g, k))

    def avg(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else np.nan

    return {'rho_cond': avg(rho_u), 'rho_cond_s': avg(rho_s),
            'ndcg5_cond': avg(ndcg_u), 'top5_cond': avg(top_u)}


def write_csv(name, rows):
    if not rows:
        return None
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    fields = list(rows[0])
    fields.extend(k for row in rows for k in row if k not in fields)
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    return path


def proposed_pipeline(bounds='eng', weight='game'):
    """第三章方法的两种冻结方式：'eng' 平台工程边界，'quant' 训练窗口分位点。"""
    if bounds == 'eng':
        return core.Pipeline(weight=weight, missing='exclude', bounds='frozen',
                             ideal='frozen', given_bounds=ENG_BOUNDS,
                             label='proposed-eng')
    return core.Pipeline(weight=weight, missing='exclude', bounds='frozen',
                         ideal='frozen', bounds_mode='quantile', label='proposed-quant')


def reversal_rate(a, b):
    """两个得分向量在同一节点集合上的秩反转率（忽略并列）。"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 2:
        return np.nan
    iu = np.triu_indices(a.size, 1)
    sa = np.sign(a[:, None] - a[None, :])[iu]
    sb = np.sign(b[:, None] - b[None, :])[iu]
    m = (sa != 0) & (sb != 0)
    return float((sa[m] != sb[m]).mean()) if m.any() else np.nan


# --------------------------------------------------------------------------
# 实验 A：参考空间冻结带来的跨主体 / 跨时刻可比性
# --------------------------------------------------------------------------
def arms_a():
    """(label, 流水线工厂, 拟合方式)；拟合方式决定权重与边界由谁确定。

    per_subject 每个调度主体用自己的公开样本拟合（第三章字面表述）；
    shared      平台级参考样本拟合一次后所有主体共用（本文建议的可比口径）；
    snapshot    每个快照/主体重新拟合（经典做法）。

    工厂接收该主体应使用的标定记录；只有 game_dq 会用到它，其余 arm 忽略。
    dq-shared / dq-per-subject 用来检验"组合系数属于冻结参考空间"这条规定：
    alpha 由标定集决定，若各主体自行标定，则同一节点的得分不再可比。
    """
    return [
        ('proposed-shared', lambda calib=None: core.Pipeline(
            weight='game', missing='exclude', bounds='frozen', ideal='frozen',
            given_bounds=ENG_BOUNDS, label='proposed-shared'), 'shared'),
        ('proposed-eng', lambda calib=None: core.Pipeline(
            weight='game', missing='exclude', bounds='frozen', ideal='frozen',
            given_bounds=ENG_BOUNDS, label='proposed-eng'), 'per_subject'),
        ('proposed-quant', lambda calib=None: core.Pipeline(
            weight='game', missing='exclude', bounds='frozen', ideal='frozen',
            bounds_mode='quantile', label='proposed-quant'), 'per_subject'),
        ('frozen-bounds+dyn-ideal', lambda calib=None: core.Pipeline(
            weight='game', missing='exclude', bounds='frozen', ideal='snapshot',
            given_bounds=ENG_BOUNDS, label='frozen-bounds+dyn-ideal'), 'per_subject'),
        ('classic-snapshot', lambda calib=None: core.Pipeline(
            weight='game', missing='exclude', bounds='snapshot', ideal='snapshot',
            bounds_mode='minmax', label='classic-snapshot'), 'snapshot'),
        ('dq-shared', lambda calib=None: core.Pipeline(
            weight='game_dq', missing='exclude', bounds='frozen', ideal='frozen',
            given_bounds=ENG_BOUNDS, calib=calib, label='dq-shared'), 'shared'),
        ('dq-per-subject', lambda calib=None: core.Pipeline(
            weight='game_dq', missing='exclude', bounds='frozen', ideal='frozen',
            given_bounds=ENG_BOUNDS, calib=calib, label='dq-per-subject'),
         'per_subject'),
    ]


def exp_a(args):
    rows = []
    for t in range(args.trials):
        tr = Trial(1000 + t, M=args.nodes, ratio=args.ratio, mask_mode=args.mask,
                   heterogeneity=1.0, redundancy=0.3, load=args.load,
                   j_eval=args.j_eval, j_task=args.j_task,
                   sigma_profile=base_sigma(args))
        n_sub = 4
        subs = [sc.public_mask(tr.meta, tr.rng, ratio=args.ratio, mode=args.mask)
                for _ in range(n_sub)]
        X_te = tr.snap_te[0]
        # 同一时刻、部分节点状态完全未变的另一快照，用于跨时刻可比性
        X_alt = perturb(tr.X_base, tr.rng, args.load)
        held = np.zeros(len(tr.pub), dtype=bool)
        held[::2] = True
        X_alt[held] = X_te[held]
        cap = sc.true_capability(X_te, tr.tasks_eval)

        for label, factory, how in arms_a():
            shared = None
            if how == 'shared':                      # 平台级参考样本，只拟合一次
                shared = factory(tr.calib_records()).fit(tr.X_tr, tr.pub_tr)
            per_sub, drift_max, drift_mean, revs, alphas = [], [], [], [], []
            for pu in subs:
                if shared is not None:
                    p = shared
                else:
                    # 各主体自行标定：标定集只含该主体可见的节点
                    p = factory(tr.calib_records(pub=pu))
                    if how != 'snapshot':
                        p.fit(tr.X_tr, np.tile(pu, len(tr.snap_tr)))
                per_sub.append((pu, p, p.score(X_te, pu)['s']))
                alphas.append(p.info.get('alpha_E', np.nan) if p.info else np.nan)
            for i in range(n_sub):
                for j in range(i + 1, n_sub):
                    both = per_sub[i][0] & per_sub[j][0]
                    if both.sum() < 3:
                        continue
                    d = np.abs(per_sub[i][2][both] - per_sub[j][2][both])
                    drift_max.append(float(np.nanmax(d)))
                    drift_mean.append(float(np.nanmean(d)))
                    revs.append(reversal_rate(per_sub[i][2][both], per_sub[j][2][both]))
            pu0, p0, s0 = per_sub[0]
            s_alt = p0.score(X_alt, pu0)['s']
            hp = held & pu0
            acc = accuracy(np.where(pu0, s0, np.nan), np.where(pu0, cap, np.nan))
            av = np.array(alphas, dtype=float)
            rows.append({
                'trial': t, 'arm': label,
                'drift_subj_max': float(np.mean(drift_max)),
                'drift_subj_mean': float(np.mean(drift_mean)),
                'reversal_subj': float(np.nanmean(revs)),
                'drift_time_max': float(np.nanmax(np.abs(s_alt[hp] - s0[hp]))),
                'reversal_time': reversal_rate(s0[hp], s_alt[hp]),
                'rho_truth': acc['rho'], 'ndcg5': acc['ndcg5'],
                # 组合系数在各主体间的离散程度：本文建议的冻结口径下恒为 0
                'alpha_spread': (float(np.nanmax(av) - np.nanmin(av))
                                 if np.any(np.isfinite(av)) else np.nan),
            })
    return rows


def task_outcome(out, X, pub, tasks, T_all, rule='utility', match_mode='asymmetric',
                 beta=None, rng=None, indicator=None, lam_plus=None,
                 anchor_scale=core.CAPACITY_SOFT_FACTOR):
    """把度量结果用于任务--节点匹配，用真实完成时间评价决策质量。

    除竞争比、违约率、命中率外还记录选中节点的 omega 加权过供量 over 与欠供量 under：
    lambda^+ 的作用本来就不是缩短本任务的完成时间，而是少占用不上的能力，
    只看竞争比会系统性地偏向 lambda^+ = 0。
    """
    cr, viol, hit, over, under, blocked_next, empty = [], [], [], [], [], [], 0
    for j, task in enumerate(tasks):
        i, cand, _ = core.select_node(out, X, pub, task, rule=rule,
                                      match_mode=match_mode, beta=beta,
                                      rng=rng, indicator=indicator,
                                      lam_plus=lam_plus,
                                      anchor_scale=anchor_scale)
        if i < 0:
            empty += 1
            continue
        Tc = T_all[cand, j]
        Tc = Tc[np.isfinite(Tc)]
        Ti = T_all[i, j]
        if Tc.size == 0 or not np.isfinite(Ti):
            continue
        best = float(Tc.min())
        cr.append(Ti / best)
        viol.append(float(Ti > task.deadline))
        hit.append(float(Ti <= best * (1 + 1e-9)))
        theta = core.demand_anchor(task, out['ell'], out['u'], active=out['active'],
                                   capacity_factor=anchor_scale)
        un, ov = core.supply_gap(out['Z'], theta, task, out['active'], i)
        under.append(un)
        over.append(ov)
        if len(tasks) > 1:
            nxt = tasks[(j + 1) % len(tasks)]
            post = np.asarray(X[i], dtype=float).copy()
            post[IDX['m_av']] = max(0.0, post[IDX['m_av']] - task.mem_req)
            post[IDX['d_av']] = max(0.0, post[IDX['d_av']] - task.disk_req)
            blocked_next.append(float(not bool(core.feasible_mask(
                post[None, :], nxt, np.array([True]))[0])))
    if not cr:
        return {'cr': np.nan, 'cr_p90': np.nan, 'viol': np.nan, 'hit': np.nan,
                'over': np.nan, 'under': np.nan, 'blocked_next': np.nan,
                'empty': empty / max(len(tasks), 1)}
    return {'cr': float(np.mean(cr)), 'cr_p90': float(np.percentile(cr, 90)),
            'viol': float(np.mean(viol)), 'hit': float(np.mean(hit)),
            'over': float(np.nanmean(over)), 'under': float(np.nanmean(under)),
            'blocked_next': float(np.mean(blocked_next)) if blocked_next else np.nan,
            'empty': empty / len(tasks)}


def sequential_outcome(out, X, pub, tasks, T_all, rule='utility',
                       match_mode='asymmetric', beta=None, rng=None,
                       indicator=None, lam_plus=None,
                       anchor_scale=core.CAPACITY_SOFT_FACTOR, target_load=1.2,
                       repetitions=4):
    """FCFS event simulation with one execution slot and capacity reservations.

    Arrivals are shared across arms through the supplied RNG seed. A task that
    has a statically feasible node waits for the next completion when current
    reservations make every node infeasible; permanently infeasible tasks drop.
    Each busy node is unavailable until completion; memory and disk are also
    reserved for utilization accounting. Compute-sharing slowdowns are outside
    this compact simulator because the truth model has no such term.
    """
    X = np.asarray(X, dtype=float)
    pub = np.asarray(pub, dtype=bool)
    rng = rng or np.random.default_rng(0)
    best = []
    for j in range(len(tasks)):
        finite = T_all[np.isfinite(T_all[:, j]), j]
        best.append(float(finite.min()) if finite.size else np.nan)
    best = np.asarray(best, dtype=float)
    finite_best = best[np.isfinite(best)]
    if finite_best.size == 0:
        return {'seq_wait': np.nan, 'seq_response_p90': np.nan,
                'seq_viol': np.nan, 'seq_throughput': 0.0,
                'seq_mem_util': np.nan, 'seq_disk_util': np.nan,
                'seq_drop': 1.0, 'seq_slowdown': np.nan}
    seq_cols = np.tile(np.arange(len(tasks), dtype=int), int(repetitions))
    seq_tasks = [tasks[j] for j in seq_cols]
    mean_gap = float(np.median(finite_best)) / max(target_load * int(pub.sum()), 1.0)
    arrivals = np.cumsum(rng.exponential(max(mean_gap, 1e-9), len(seq_tasks)))
    active = [[] for _ in range(X.shape[0])]
    waits, responses, violations, slowdowns = [], [], [], []
    mem_area = disk_area = 0.0
    finishes = []
    dropped = 0
    clock = 0.0

    def release(now):
        for jobs in active:
            jobs[:] = [job for job in jobs if job[0] > now]

    def available_state(now):
        release(now)
        state = X.copy()
        for i, jobs in enumerate(active):
            if jobs:
                state[i, IDX['m_av']] -= sum(job[1] for job in jobs)
                state[i, IDX['d_av']] -= sum(job[2] for job in jobs)
                state[i, IDX['c_cpu']] = 0.0
                state[i, IDX['c_gpu']] = 0.0
                state[i, IDX['c_npu']] = 0.0
        state[:, IDX['m_av']] = np.maximum(state[:, IDX['m_av']], 0.0)
        state[:, IDX['d_av']] = np.maximum(state[:, IDX['d_av']], 0.0)
        return state

    for pos, (j, task) in enumerate(zip(seq_cols, seq_tasks)):
        if not core.feasible_mask(X, task, pub).any():
            dropped += 1
            continue
        decision = max(float(arrivals[pos]), clock)
        while True:
            state = available_state(decision)
            Z = core.normalize(state, out['ell'], out['u'], active=out['active'])
            Z[~pub] = np.nan
            s = core.topsis(Z, out['w'], out['active'],
                            ideal=out.get('ideal', 'frozen'),
                            distance=out.get('distance', 'linear'))
            s[~pub] = np.nan
            dynamic_out = {**out, 's': s, 'Z': Z}
            i, _, _ = core.select_node(
                dynamic_out, state, pub, task, rule=rule,
                match_mode=match_mode, beta=beta, rng=rng,
                indicator=indicator, lam_plus=lam_plus,
                anchor_scale=anchor_scale)
            if i >= 0:
                break
            pending = [job[0] for jobs in active for job in jobs if job[0] > decision]
            if not pending:
                dropped += 1
                i = -1
                break
            decision = min(pending)
        if i < 0:
            continue
        duration = float(T_all[i, j])
        finish = decision + duration
        active[i].append((finish, float(task.mem_req), float(task.disk_req)))
        clock = decision
        wait = decision - float(arrivals[pos])
        response = wait + duration
        waits.append(wait)
        responses.append(response)
        violations.append(float(response > task.deadline))
        slowdowns.append(response / max(best[j], 1e-12))
        mem_area += float(task.mem_req) * duration
        disk_area += float(task.disk_req) * duration
        finishes.append(finish)

    if not finishes:
        return {'seq_wait': np.nan, 'seq_response_p90': np.nan,
                'seq_viol': np.nan, 'seq_throughput': 0.0,
                'seq_mem_util': np.nan, 'seq_disk_util': np.nan,
                'seq_drop': 1.0, 'seq_slowdown': np.nan}
    horizon = max(max(finishes) - float(arrivals[0]), 1e-12)
    mem_cap = max(float(X[pub, IDX['m_av']].sum()), 1e-12)
    disk_cap = max(float(X[pub, IDX['d_av']].sum()), 1e-12)
    return {'seq_wait': float(np.mean(waits)),
            'seq_response_p90': float(np.percentile(responses, 90)),
            'seq_viol': float(np.mean(violations)),
            'seq_throughput': len(finishes) / horizon,
            'seq_mem_util': mem_area / (mem_cap * horizon),
            'seq_disk_util': disk_area / (disk_cap * horizon),
            'seq_drop': dropped / max(len(seq_tasks), 1),
            'seq_slowdown': float(np.mean(slowdowns))}


def cluster_rows(rows, by=('trial',)):
    """Average repeated scenario cells before inferential testing.

    Cells sharing a trial/seed are not independent replicates.  Numeric
    outcomes are therefore reduced within the requested cluster keys before
    paired Wilcoxon/bootstrap summaries are computed.
    """
    by = tuple(by)
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in by)
        groups.setdefault(key, []).append(row)
    out = []
    for key, group in groups.items():
        row = {k: v for k, v in zip(by, key)}
        fields = set().union(*(r.keys() for r in group))
        for field in fields - set(by):
            vals = []
            for r in group:
                try:
                    v = float(r.get(field, np.nan))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v):
                    vals.append(v)
            row[field] = float(np.mean(vals)) if vals else np.nan
        out.append(row)
    return out


# --------------------------------------------------------------------------
# 实验 B：非公开节点记为 \bot 还是 0
# --------------------------------------------------------------------------
# 两种赋权口径都跑：检验 \bot 约定的结论是否依赖组合系数怎么定。
# 填 0 不只扭曲基权重，还会让 alpha 在扭曲后的样本上重新标定，多一条污染通路。
B_WEIGHTS = ('game', 'game_dq')


def exp_b(args):
    rows = []
    ratios = [0.2, 0.4, 0.6, 0.8]
    for t in range(args.trials):
        for pi in ratios:
            tr = Trial(2000 + t, M=args.nodes, ratio=pi, mask_mode=args.mask,
                       heterogeneity=1.0, redundancy=0.3, load=args.load,
                       j_eval=args.j_eval, j_task=args.j_task,
                       sigma_profile=base_sigma(args))
            X_te = tr.snap_te[0]
            cap = tr.truth(X_te)
            T_all = sc.true_time_matrix(X_te, tr.tasks)
            rec = tr.calib_records()
            for wname in B_WEIGHTS:
                w_ref, a_ref = None, None
                for miss in ('exclude', 'zero_fill', 'mean_impute'):
                    pipe = core.Pipeline(weight=wname, missing=miss, bounds='frozen',
                                         ideal='frozen', given_bounds=ENG_BOUNDS,
                                         calib=rec, label=miss).fit(tr.X_tr, tr.pub_tr)
                    out = pipe.score(X_te, tr.pub)
                    acc = accuracy(out['s'], cap)
                    alpha = float(pipe.info.get('alpha_E', np.nan))
                    if miss == 'exclude':
                        w_ref = out['w'].copy()
                        a_ref = alpha
                    dw = core.dim_weights(out['w'])
                    res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all,
                                       rng=np.random.default_rng(t))
                    cnd = cond_accuracy(out, X_te, tr.pub, tr.tasks, T_all)
                    rows.append({
                        'trial': t, 'ratio': pi, 'weight': wname, 'arm': miss,
                        'rho_cond': cnd['rho_cond'], 'rho_cond_s': cnd['rho_cond_s'],
                        'ndcg5_cond': cnd['ndcg5_cond'], 'top5_cond': cnd['top5_cond'],
                        'rho_truth': acc['rho'], 'tau_truth': acc['tau'],
                        'ndcg5': acc['ndcg5'], 'top5': acc['top5'],
                        'w_l1_vs_exclude': float(np.abs(out['w'] - w_ref).sum()),
                        'alpha_E': alpha,
                        'alpha_l1_vs_exclude': abs(alpha - a_ref),
                        'W_C': dw['C'], 'W_N': dw['N'], 'W_S': dw['S'],
                        'cr': res['cr'], 'viol': res['viol'], 'hit': res['hit'],
                    })
    return rows


# --------------------------------------------------------------------------
# 实验 C：赋权方法比较（一次博弈组合 vs 单一赋权 vs 二级层次赋权）
# --------------------------------------------------------------------------
WEIGHT_ARMS = ('equal', 'subjective', 'entropy', 'critic', 'mean_combine',
               'game_norm', 'hier_game', 'game', 'game3', 'game_dq')
REDUNDANT = [IDX[n] for n in ('q_mem', 'd_av', 'q_io')]   # 被耦合的冗余指标
WEAK = [IDX[n] for n in ('q_io', 'q_mem')]                # 'fleet' 档中近乎不可区分的指标


def exp_c(args):
    rows, curves = [], []
    profiles = sc.SIGMA_PROFILES if args.sigma == 'both' else (args.sigma,)
    for t in range(args.trials):
        for prof in profiles:
            for mix in ('mixed', 'gpu_train', 'data_etl'):
                for red in (0.0, 0.5, 0.9):
                    for het in (0.6, 1.0, 1.4):
                        tr = Trial(3000 + t, M=args.nodes, ratio=args.ratio,
                                   mask_mode=args.mask, heterogeneity=het,
                                   redundancy=red, load=args.load, mix=mix,
                                   j_eval=args.j_eval, j_task=args.j_task,
                                   sigma_profile=prof, j_cal=args.j_cal)
                        X_te = tr.snap_te[0]
                        cap = tr.truth(X_te)
                        T_all = sc.true_time_matrix(X_te, tr.tasks)
                        rec = tr.calib_records()
                        cell = {'trial': t, 'sigma': prof, 'mix': mix,
                                'redundancy': red, 'heterogeneity': het}
                        base, dq, cell_rows = None, None, []
                        for wm in WEIGHT_ARMS:
                            pipe = core.Pipeline(
                                weight=wm, missing='exclude', bounds='frozen',
                                ideal='frozen', given_bounds=ENG_BOUNDS,
                                calib=rec, label=wm).fit(tr.X_tr, tr.pub_tr)
                            if wm == 'game':
                                base = pipe
                            elif wm == 'game_dq':
                                dq = pipe
                            out = pipe.score(X_te, tr.pub)
                            acc = accuracy(out['s'], cap)
                            res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all,
                                               rng=np.random.default_rng(t))
                            cnd = cond_accuracy(out, X_te, tr.pub, tr.tasks, T_all)
                            dw = core.dim_weights(out['w'])
                            cell_rows.append({
                                **cell, 'arm': wm,
                                'rho_cond': cnd['rho_cond'],
                                'rho_cond_s': cnd['rho_cond_s'],
                                'ndcg5_cond': cnd['ndcg5_cond'],
                                'top5_cond': cnd['top5_cond'],
                                'rho_truth': acc['rho'], 'tau_truth': acc['tau'],
                                'ndcg5': acc['ndcg5'], 'top5': acc['top5'],
                                'cr': res['cr'], 'viol': res['viol'], 'hit': res['hit'],
                                'w_redundant': float(out['w'][REDUNDANT].sum()),
                                'w_weak': float(out['w'][WEAK].sum()),
                                'alpha_E': pipe.info.get('alpha_E', np.nan),
                                'alpha_C': pipe.info.get('alpha_C', np.nan),
                                'alpha_S': pipe.info.get('alpha_S', np.nan),
                                'W_C': dw['C'], 'W_N': dw['N'], 'W_S': dw['S'],
                            })
                        # 同一对基权重 (w^E, w^C) 在测试时刻上的决策质量曲线：
                        # 用于区分“alpha 标定失败”与“alpha 本来就无关紧要”。
                        rec_te = core.CalibRecords(X=X_te, pub=tr.pub,
                                                   tasks=tuple(tr.tasks), T=T_all)
                        grid, J_te = core.alpha_quality_curve(
                            base.info['w_E'], base.info['w_C'], rec_te,
                            base.ell, base.u, base.active)
                        J_cal = np.asarray(dq.info['J_cal'], dtype=float)
                        a_or = core.pick_alpha(grid, J_te, smooth=False)
                        ndcg_or = float(np.nanmax(J_te)) if np.any(np.isfinite(J_te)) \
                            else np.nan
                        for r in cell_rows:
                            r['alpha_oracle'] = a_or
                            r['ndcg5_oracle'] = ndcg_or
                        rows.extend(cell_rows)
                        curves.extend({**cell, 'alpha': float(a),
                                       'ndcg5_test': float(jt), 'ndcg5_cal': float(jc)}
                                      for a, jt, jc in zip(grid, J_te, J_cal))
    return rows, curves


# --------------------------------------------------------------------------
# 实验 D：需求锚定的非对称匹配
# --------------------------------------------------------------------------
MATCH_ARMS = (
    ('utility-asym', dict(rule='utility', match_mode='asymmetric')),
    ('score-only', dict(rule='score_only')),
    ('match-only', dict(rule='match_only')),
    ('utility-sym', dict(rule='utility', match_mode='symmetric')),
    ('utility-under', dict(rule='utility', match_mode='under_only')),
    ('greedy-cpu', dict(rule='indicator', indicator='c_cpu')),
    ('random-feasible', dict(rule='random')),
)

# lambda^+ 扫描网格。lambda^- 保持任务自带的 U(2,4) 不变，只动过供惩罚：
# 0 与 match_mode='under_only' 等价（用作交叉验证），3.0 已进入 lambda^+ ~ lambda^- 的对称区，
# 0.2--0.6 是 3.3.3 现有取值区间，扫描的目的就是检验这个区间凭什么。
LAM_PLUS_GRID = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0)

# 匹配规则在两种赋权口径下各跑一遍：s_i 换了权重会平移竞争比的绝对水平，
# 但“需求锚定 + 非对称惩罚优于只看分数/只看匹配/对称惩罚”这个相对结论不该依赖赋权。
# beta 与 lambda^+ 扫描只在 game_dq（第三章拟采用的口径）上跑一遍即可。
D_WEIGHTS = ('game', 'game_dq')


def exp_d(args):
    rows, sweep, lam = [], [], []
    for t in range(args.trials):
        tr = Trial(4000 + t, M=args.nodes, ratio=args.ratio, mask_mode=args.mask,
                   heterogeneity=1.0, redundancy=0.3,
                   j_eval=args.j_eval, j_task=args.j_task,
                   sigma_profile=base_sigma(args))
        X_te = tr.snap_te[0]
        T_all = sc.true_time_matrix(X_te, tr.tasks)
        rec = tr.calib_records()
        outs = {}
        for wname in D_WEIGHTS:
            pipe = core.Pipeline(weight=wname, missing='exclude', bounds='frozen',
                                 ideal='frozen', given_bounds=ENG_BOUNDS,
                                 calib=rec, label=wname).fit(tr.X_tr, tr.pub_tr)
            outs[wname] = pipe.score(X_te, tr.pub)
            for name, kw in MATCH_ARMS:
                res = task_outcome(outs[wname], X_te, tr.pub, tr.tasks, T_all,
                                   rng=np.random.default_rng(t), **kw)
                seq = sequential_outcome(
                    outs[wname], X_te, tr.pub, tr.tasks, T_all,
                    rng=np.random.default_rng(440000 + t), **kw)
                rows.append({'trial': t, 'weight': wname, 'arm': name,
                             **res, **seq})
        out = outs['game_dq']
        for beta in np.round(np.arange(0.0, 1.01, 0.1), 2):
            res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all, rule='utility',
                               match_mode='asymmetric', beta=float(beta),
                               rng=np.random.default_rng(t))
            sweep.append({'trial': t, 'beta': float(beta), **res})
        for lp in LAM_PLUS_GRID:                 # 只动 lambda^+，beta 用任务自带值
            res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all, rule='utility',
                               match_mode='asymmetric', lam_plus=float(lp),
                               rng=np.random.default_rng(t))
            lam.append({'trial': t, 'lam_plus': float(lp), **res})
        # 任务自带的随机 lambda^+（3.3.3 现有设定）作为扫描曲线上的参照点
        res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all, rule='utility',
                           match_mode='asymmetric', rng=np.random.default_rng(t))
        lam.append({'trial': t, 'lam_plus': -1.0, **res})   # -1 = 每指标 U(0.2,0.6)
    return rows, sweep, lam


# --------------------------------------------------------------------------
# 实验 E：退化情形、样本规模与复杂度
# --------------------------------------------------------------------------
def exp_e(args):
    checks, rows = [], []
    tr = Trial(9001, M=args.nodes, ratio=args.ratio, mask_mode=args.mask,
               sigma_profile=base_sigma(args))
    X, pub = tr.X_tr, tr.pub_tr

    # (1) 常量指标列必须被剔除出 K^circ
    Xc = X.copy()
    Xc[:, IDX['c_npu']] = 3.0
    p = core.Pipeline(weight='game', bounds_mode='quantile').fit(Xc, pub)
    checks.append(('常量指标被剔除 (u_k = ell_k -> k 不在 K^circ)',
                   not bool(p.active[IDX['c_npu']]) and abs(p.w.sum() - 1.0) < 1e-12))

    # (2) K^circ = 空集 -> 综合评分为 \bot
    Xk = np.tile(X[0], (X.shape[0], 1))
    p2 = core.Pipeline(weight='game', bounds_mode='quantile').fit(Xk, pub)
    s2 = p2.score(Xk, pub)['s']
    checks.append(('K^circ 为空时 s_i = \\bot', bool(np.all(np.isnan(s2)))))

    # (3) 训练记录 n < 2 -> 均匀权重
    one = np.zeros(X.shape[0], dtype=bool)
    one[np.flatnonzero(pub)[0]] = True
    p3 = core.Pipeline(weight='game', given_bounds=ENG_BOUNDS).fit(X, one)
    nz = p3.w[p3.active]
    checks.append(('n < 2 时退化为均匀权重',
                   bool(np.allclose(nz, nz[0])) and abs(p3.w.sum() - 1.0) < 1e-12))

    # (4) 非公开节点的得分恒为 \bot，且不被 0 代替
    p4 = proposed_pipeline('eng').fit(X, pub)
    s4 = p4.score(tr.snap_te[0], tr.pub)['s']
    checks.append(('非公开节点 s_i = \\bot（非 0）',
                   bool(np.all(np.isnan(s4[~tr.pub]))) and bool(np.all(np.isfinite(s4[tr.pub])))))

    # (5) 组合系数与权重的合法性
    p5 = proposed_pipeline('eng').fit(X, pub)
    a_e, a_c = p5.info['alpha_E'], p5.info['alpha_C']
    checks.append(('alpha >= 0 且 alpha_E + alpha_C = 1',
                   a_e >= 0 and a_c >= 0 and abs(a_e + a_c - 1.0) < 1e-12))
    checks.append(('w* >= 0 且 sum w* = 1',
                   bool(np.all(p5.w >= 0)) and abs(p5.w.sum() - 1.0) < 1e-12))
    checks.append(('W_C + W_N + W_S = 1',
                   abs(sum(core.dim_weights(p5.w).values()) - 1.0) < 1e-12))

    # (6)--(9) 稳健性推断必须以独立 seed 为样本，不能从单个场景作优越性结论。
    logging_grid = ((0.0, 0.15, False), (0.2, 0.15, False),
                    (0.5, 0.15, False), (1.0, 0.15, False),
                    (0.2, 0.05, False), (0.2, 0.30, False),
                    (0.2, 0.15, True))
    for t in range(args.trials):
        tr_s = Trial(9100 + t, M=args.nodes, ratio=args.ratio,
                     mask_mode=args.mask, sigma_profile=base_sigma(args),
                     load=args.load, j_eval=args.j_eval, j_task=args.j_task,
                     j_cal=args.j_cal)
        X_s, pub_s = tr_s.X_tr, tr_s.pub_tr
        X_te = tr_s.snap_te[0]
        cap = tr_s.truth(X_te)
        T_te = sc.true_time_matrix(X_te, tr_s.tasks)
        out_linear = None

        # TOPSIS 权重进入欧氏距离的敏感性：linear 对应 w^2 距离影响，
        # sqrt 对应 w 的距离影响。
        for distance in ('linear', 'sqrt'):
            pdist = core.Pipeline(weight='game', missing='exclude', bounds='frozen',
                                  ideal='frozen', given_bounds=ENG_BOUNDS,
                                  distance=distance).fit(X_s, pub_s)
            out = pdist.score(X_te, tr_s.pub)
            if distance == 'linear':
                out_linear = out
            acc = accuracy(out['s'], cap)
            cnd = cond_accuracy(out, X_te, tr_s.pub, tr_s.tasks, T_te)
            res = task_outcome(out, X_te, tr_s.pub, tr_s.tasks, T_te,
                               rng=np.random.default_rng(920000 + t))
            rows.append({'kind': 'distance_sensitivity', 'trial': t,
                         'n': int(pub_s.sum()), 'distance': distance,
                         'noise': np.nan, 'w_l1_vs_full': np.nan,
                         'alpha_E': pdist.info.get('alpha_E', np.nan),
                         'rho_truth': acc['rho'], 'ndcg5': acc['ndcg5'],
                         'ndcg5_cond': cnd['ndcg5_cond'], 'cr': res['cr'],
                         'viol': res['viol'], 'blocked_next': res['blocked_next'],
                         'seconds': np.nan})

        # 公开指标测量噪声与量化鲁棒性；真值仍由未扰动状态计算。
        for noise in (0.0, 0.02, 0.05, 0.10):
            rng_noise = np.random.default_rng(930000 + 1000 * t + int(noise * 1000))
            X_obs = np.maximum(0.0, X_te * (
                1.0 + noise * rng_noise.standard_normal(X_te.shape)))
            if noise > 0:
                X_obs = np.round(X_obs, decimals=3)
            out = core.Pipeline(weight='game', missing='exclude', bounds='frozen',
                                ideal='frozen', given_bounds=ENG_BOUNDS).fit(
                                    X_s, pub_s).score(X_obs, tr_s.pub)
            acc = accuracy(out['s'], cap)
            cnd = cond_accuracy(out, X_obs, tr_s.pub, tr_s.tasks, T_te)
            res = task_outcome(out, X_obs, tr_s.pub, tr_s.tasks, T_te,
                               rng=np.random.default_rng(940000 + t))
            rows.append({'kind': 'noise_robustness', 'trial': t,
                         'n': int(pub_s.sum()), 'distance': 'linear',
                         'noise': noise, 'w_l1_vs_full': np.nan,
                         'alpha_E': out['info'].get('alpha_E', np.nan),
                         'rho_truth': acc['rho'], 'ndcg5': acc['ndcg5'],
                         'ndcg5_cond': cnd['ndcg5_cond'], 'cr': res['cr'],
                         'viol': res['viol'], 'blocked_next': res['blocked_next'],
                         'seconds': np.nan})

        # 容量软目标相对硬门槛的倍率消融。
        for factor in (1.0, 1.1, 1.25, 1.5, 2.0):
            cnd = cond_accuracy(out_linear, X_te, tr_s.pub, tr_s.tasks, T_te,
                                anchor_scale=factor)
            res = task_outcome(out_linear, X_te, tr_s.pub, tr_s.tasks, T_te,
                               anchor_scale=factor,
                               rng=np.random.default_rng(950000 + t))
            rows.append({'kind': 'anchor_sensitivity', 'trial': t,
                         'n': int(pub_s.sum()), 'distance': 'linear',
                         'noise': np.nan, 'anchor_scale': factor,
                         'ndcg5_cond': cnd['ndcg5_cond'], 'cr': res['cr'],
                         'viol': res['viol'], 'over': res['over'],
                         'under': res['under'], 'blocked_next': res['blocked_next'],
                         'seconds': np.nan})

        # 行为策略探索率、覆盖率以及截断 IPW 的敏感性。
        for explore, coverage, ipw in logging_grid:
            rec = tr_s.calib_records(explore=explore, coverage=coverage, ipw=ipw)
            pipe = core.Pipeline(weight='game_dq', missing='exclude', bounds='frozen',
                                 ideal='frozen', given_bounds=ENG_BOUNDS,
                                 calib=rec).fit(X_s, pub_s)
            out = pipe.score(X_te, tr_s.pub)
            cnd = cond_accuracy(out, X_te, tr_s.pub, tr_s.tasks, T_te)
            res = task_outcome(out, X_te, tr_s.pub, tr_s.tasks, T_te,
                               rng=np.random.default_rng(960000 + t))
            logged_tasks = int((np.asarray(rec.observed).sum(axis=0) >= 3).sum())
            rows.append({'kind': 'logging_sensitivity', 'trial': t,
                         'n': int(pub_s.sum()), 'distance': 'linear',
                         'noise': np.nan, 'explore': explore,
                         'coverage': coverage, 'ipw': int(ipw),
                         'logged_tasks': logged_tasks,
                         'logged_fraction': float(np.asarray(rec.observed).mean()),
                         'alpha_E': pipe.info.get('alpha_E', np.nan),
                         'ndcg5_cond': cnd['ndcg5_cond'], 'cr': res['cr'],
                         'viol': res['viol'], 'seconds': np.nan})

    # (10) 训练样本规模对权重的影响（收敛性）
    w_full = p5.w
    idx_pub = np.flatnonzero(pub)
    for n in (10, 50, 200, 1000, min(4000, idx_pub.size)):
        if n > idx_pub.size:
            continue
        sel = np.zeros(X.shape[0], dtype=bool)
        sel[tr.rng.choice(idx_pub, size=n, replace=False)] = True
        pn = core.Pipeline(weight='game', given_bounds=ENG_BOUNDS).fit(X, sel)
        rows.append({'kind': 'sample_size', 'n': n, 'distance': 'linear', 'noise': np.nan,
                     'w_l1_vs_full': float(np.abs(pn.w - w_full).sum()),
                     'alpha_E': pn.info['alpha_E'], 'seconds': np.nan})

    # (9) 复杂度：拟合耗时随训练记录数线性增长（K 固定为 9）
    for n in (1000, 5000, 20000, 80000):
        Xb = np.repeat(X, max(1, n // X.shape[0]) + 1, axis=0)[:n]
        pb = np.repeat(pub, max(1, n // X.shape[0]) + 1)[:n]
        t0 = time.perf_counter()
        core.Pipeline(weight='game', given_bounds=ENG_BOUNDS).fit(Xb, pb)
        rows.append({'kind': 'timing', 'n': n, 'distance': 'linear', 'noise': np.nan,
                     'w_l1_vs_full': np.nan,
                     'alpha_E': np.nan, 'seconds': time.perf_counter() - t0})

    # (12) 标定的额外开销：alpha 网格搜索与维度配比单纯形搜索都不随 n 增长，
    #     而是随标定请求数 J_cal 与候选节点数线性增长（每个格点要重排一次候选集），
    #     因此必须与 (7) 分开计时——复杂度陈述里这是两个不同的量。
    #     kind='timing_calib' 的 n 记的是 J_cal，不是训练记录数。
    base_fit = core.Pipeline(weight='game', missing='exclude', bounds='frozen',
                             ideal='frozen', given_bounds=ENG_BOUNDS)
    t0 = time.perf_counter()
    base_fit.fit(X, pub)
    sec_base = time.perf_counter() - t0
    for jc in (30, 60, 120, 240):
        tasks = sc.generate_tasks(jc, np.random.default_rng(9100 + jc))
        rec = behavior_log_records(X, pub, tasks, seed=9700 + jc)
        for kind, wname in (('timing_calib_alpha', 'game_dq'),
                            ('timing_calib_dim', 'dq_dim')):
            t0 = time.perf_counter()
            core.Pipeline(weight=wname, missing='exclude', bounds='frozen',
                          ideal='frozen', given_bounds=ENG_BOUNDS,
                          calib=rec).fit(X, pub)
            rows.append({'kind': kind, 'n': jc, 'distance': 'linear', 'noise': np.nan,
                         'w_l1_vs_full': np.nan,
                         'alpha_E': np.nan,
                         'seconds': time.perf_counter() - t0 - sec_base})
    rows.append({'kind': 'timing_base_fit', 'n': int(pub.sum()), 'distance': 'linear', 'noise': np.nan,
                 'w_l1_vs_full': np.nan, 'alpha_E': np.nan, 'seconds': sec_base})
    return checks, rows


# --------------------------------------------------------------------------
# 实验 F：维度配比的可恢复性（需求分布按维度倾斜）
# --------------------------------------------------------------------------
F_ARMS = ('equal', 'subjective', 'entropy', 'critic', 'hier_game', 'game',
          'game_dq', 'dq_dim')
# 五种需求分布：mixed 均衡；cpu_batch/npu_infer 偏算力维；data_etl 偏网络与 I/O 维；
# gpu_train 偏算力但同时吃内存带宽与存储，用于检验目标配比是否真的随需求移动。
F_MIXES = ('mixed', 'cpu_batch', 'gpu_train', 'npu_infer', 'data_etl')


def exp_f(args):
    """维度配比 (W_C, W_N, W_S) 能否恢复出需求分布本应给出的那一组。

    目标配比 W^* 用测试时刻的真实完成时间搜出：在"维度内比例与第三章完全相同"的
    权重族里，使逐请求 NDCG@5 最大的那个配比。客观赋权（熵权/CRITIC/博弈组合）只看
    节点矩阵，与需求分布无关，因此其 W_g 在五种需求分布下逐位相同——这项检验能证伪
    "数据驱动赋权会自动反映需求"这一常见说法。dq_dim 则把维度配比交给历史决策质量。
    """
    rows = []
    profiles = sc.SIGMA_PROFILES if args.sigma == 'both' else (args.sigma,)
    for t in range(args.trials):
        for prof in profiles:
            for mix in F_MIXES:
                tr = Trial(5000 + t, M=args.nodes, ratio=args.ratio,
                           mask_mode=args.mask, heterogeneity=1.0, redundancy=0.3,
                           load=args.load, mix=mix, j_eval=args.j_eval,
                           j_task=args.j_task, sigma_profile=prof, j_cal=args.j_cal)
                X_te = tr.snap_te[0]
                T_all = sc.true_time_matrix(X_te, tr.tasks)
                rec = tr.calib_records()
                rec_te = core.CalibRecords(X=X_te, pub=tr.pub,
                                           tasks=tuple(tr.tasks), T=T_all)
                base = core.Pipeline(weight='game', missing='exclude',
                                     bounds='frozen', ideal='frozen',
                                     given_bounds=ENG_BOUNDS,
                                     label='game').fit(tr.X_tr, tr.pub_tr)
                # 目标配比：只动维度间配比时，测试时刻上决策质量最优的那一点
                profs_d, J_te = core.dim_profile_search(
                    base.w, rec_te, base.ell, base.u, base.active,
                    step=args.dim_step)
                W_or = core.pick_dim_profile(
                    profs_d, J_te,
                    default=[core.dim_weights(base.w)[g] for g in core.DIM_NAMES])
                ndcg_or = float(np.nanmax(J_te)) if np.any(np.isfinite(J_te)) else np.nan
                cell = {'trial': t, 'sigma': prof, 'mix': mix}
                for arm in F_ARMS:
                    pipe = core.Pipeline(weight=arm, missing='exclude',
                                         bounds='frozen', ideal='frozen',
                                         given_bounds=ENG_BOUNDS, calib=rec,
                                         dim_step=args.dim_step,
                                         label=arm).fit(tr.X_tr, tr.pub_tr)
                    out = pipe.score(X_te, tr.pub)
                    cnd = cond_accuracy(out, X_te, tr.pub, tr.tasks, T_all)
                    res = task_outcome(out, X_te, tr.pub, tr.tasks, T_all,
                                       rng=np.random.default_rng(t))
                    dw = core.dim_weights(out['w'])
                    Wv = np.array([dw[g] for g in core.DIM_NAMES])
                    rows.append({
                        **cell, 'arm': arm,
                        'rho_cond_s': cnd['rho_cond_s'], 'rho_cond': cnd['rho_cond'],
                        'ndcg5_cond': cnd['ndcg5_cond'], 'top5_cond': cnd['top5_cond'],
                        'cr': res['cr'], 'hit': res['hit'], 'viol': res['viol'],
                        'W_C': dw['C'], 'W_N': dw['N'], 'W_S': dw['S'],
                        'W_C_star': float(W_or[0]), 'W_N_star': float(W_or[1]),
                        'W_S_star': float(W_or[2]),
                        'dim_l1': float(np.abs(Wv - W_or).sum()),
                        'ndcg5_dim_oracle': ndcg_or,
                        'dim_gap': cnd['ndcg5_cond'] - ndcg_or,
                    })
    return rows


# --------------------------------------------------------------------------
# 汇总与显著性检验
# --------------------------------------------------------------------------
HIGHER_BETTER = {'rho_truth', 'tau_truth', 'ndcg5', 'top5', 'hit',
                 'rho_cond', 'rho_cond_s', 'ndcg5_cond', 'top5_cond',
                 'seq_throughput'}


def summarize(title, rows, metrics, ref, keyfields=('trial',)):
    """按 arm 汇总各指标的均值与自举置信区间，并与参照 arm 做配对 Wilcoxon + Holm。"""
    arms = list(dict.fromkeys(r['arm'] for r in rows))
    table = {a: {tuple(r[k] for k in keyfields): r for r in rows if r['arm'] == a}
             for a in arms}
    print('\n' + '=' * 78)
    print(title, ' | 参照 arm = %s，配对样本 = %s' % (ref, '×'.join(keyfields)))
    for metric in metrics:
        hb = metric in HIGHER_BETTER
        pvals, cache = [], []
        for a in arms:
            keys = sorted(set(table[a]) & set(table[ref]),
                          key=lambda k: tuple(map(str, k)))
            va = np.array([table[a][k][metric] for k in keys], dtype=float)
            vr = np.array([table[ref][k][metric] for k in keys], dtype=float)
            ok = np.isfinite(va) & np.isfinite(vr)
            va, vr = va[ok], vr[ok]
            if a == ref or va.size == 0:
                cache.append((a, va, vr, None))
                continue
            ps = st.paired_summary(va, vr, higher_is_better=hb,
                                   rng=np.random.default_rng(7), n_boot=4000)
            cache.append((a, va, vr, ps))
            pvals.append(ps['p'])
        adj = st.holm(pvals) if pvals else []
        rows_out, ai = [], 0
        for a, va, vr, ps in cache:
            if va.size == 0:
                continue
            pt, lo, hi = st.bootstrap_ci(va, rng=np.random.default_rng(11), n_boot=4000)
            if ps is None:
                rows_out.append((a, pt, '[%.4f, %.4f]' % (lo, hi), '--', '--', '--', '--'))
            else:
                rows_out.append((a, pt, '[%.4f, %.4f]' % (lo, hi),
                                 '%+.4f' % ps['mean_diff'],
                                 '%.2e' % adj[ai]['p_adj'],
                                 '%.0f%%' % (100 * ps['win_rate']),
                                 '%.2f' % ps['dz']))
                ai += 1
        print('\n-- %s (%s better, n=%d)' % (metric, '越大' if hb else '越小',
                                             len(cache[0][1]) if cache else 0))
        print(st.fmt_table(rows_out,
                           ['arm', 'mean', '95% CI', 'Δ vs ref', 'p_adj', 'win', 'dz']))


def finite_mean(values):
    """Mean helper that returns NaN without emitting empty-slice warnings."""
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def breakdown(title, rows, by, metric):
    """按场景单元给出各 arm 的均值，末列为最差单元表现（稳健性）。"""
    cells = sorted({r[by] for r in rows})
    arms = list(dict.fromkeys(r['arm'] for r in rows))
    out = []
    for a in arms:
        line = [a]
        for c in cells:
            v = [r[metric] for r in rows
                 if r['arm'] == a and r[by] == c and np.isfinite(r[metric])]
            line.append(float(np.mean(v)) if v else np.nan)
        vals = line[1:]
        line.append(min(vals) if metric in HIGHER_BETTER else max(vals))
        out.append(tuple(line))
    print('\n-- %s：%s 按 %s 分解（末列 = 最差单元）' % (title, metric, by))
    print(st.fmt_table(out, ['arm'] + ['%s=%s' % (by, c) for c in cells] + ['worst']))


def main():
    ap = argparse.ArgumentParser(description='实验一：多维算力度量方案评价')
    ap.add_argument('--exp', default='all', help='a,b,c,d,e 或 all')
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--nodes', type=int, default=300)
    ap.add_argument('--ratio', type=float, default=0.5, help='公开节点比例 pi')
    ap.add_argument('--mask', default='attribute', choices=('attribute', 'random'))
    ap.add_argument('--load', type=float, default=0.35)
    ap.add_argument('--sigma', default='uniform',
                    choices=('uniform', 'fleet', 'both'),
                    help="指标离散度档位：uniform 各指标区分能力接近；"
                         "fleet 同代存储/内存使 q_io、q_mem 近乎不可区分；"
                         "both 仅实验 C 支持，作为一条报告轴")
    ap.add_argument('--j-eval', dest='j_eval', type=int, default=120)
    ap.add_argument('--j-task', dest='j_task', type=int, default=50)
    ap.add_argument('--j-cal', dest='j_cal', type=int, default=120,
                    help='标定请求集规模（用于 game_dq / dq_dim 的标定）')
    ap.add_argument('--dim-step', dest='dim_step', type=float, default=core.DIM_STEP,
                    help='实验 F 中维度配比单纯形的网格步长')
    args = ap.parse_args()
    which = (('a', 'b', 'c', 'd', 'e', 'f') if args.exp == 'all'
             else tuple(args.exp.split(',')))
    t0 = time.perf_counter()

    if 'a' in which:
        rows = exp_a(args)
        print('CSV ->', write_csv('research_1_a_refspace.csv', rows))
        summarize('实验 A：冻结参考空间的可比性与秩稳定性', rows,
                  ['drift_subj_max', 'reversal_subj', 'drift_time_max',
                   'reversal_time', 'rho_truth', 'ndcg5', 'alpha_spread'],
                  ref='proposed-shared')

    if 'b' in which:
        rows = exp_b(args)
        print('CSV ->', write_csv('research_1_b_missing.csv', rows))
        for wname in B_WEIGHTS:
            sub = [r for r in rows if r['weight'] == wname]
            # Each trial is the independent replicate; the four public
            # ratios are repeated scenario cells within that trial.
            sub_cluster = cluster_rows(sub, by=('trial', 'arm'))
            summarize('实验 B（赋权口径 = %s）：非公开节点记为 \\bot 还是 0' % wname,
                      sub_cluster, ['rho_cond_s', 'rho_cond', 'ndcg5_cond', 'top5_cond',
                                    'rho_truth', 'ndcg5', 'top5', 'cr', 'viol',
                                    'w_l1_vs_exclude', 'alpha_l1_vs_exclude'],
                      ref='exclude', keyfields=('trial',))
        for m in ('rho_cond_s', 'rho_truth', 'cr', 'w_l1_vs_exclude'):
            breakdown('实验 B', [r for r in rows if r['weight'] == 'game'],
                      'ratio', m)

    if 'c' in which:
        rows, curves = exp_c(args)
        print('CSV ->', write_csv('research_1_c_weighting.csv', rows))
        print('CSV ->', write_csv('research_1_c_alpha_curve.csv', curves))
        for prof in dict.fromkeys(r['sigma'] for r in rows):
            sub = cluster_rows([r for r in rows if r['sigma'] == prof], by=('trial', 'arm'))
            summarize('实验 C（离散度档 = %s）：客观赋权比较与一次博弈组合的角点退化' % prof,
                      sub, ['rho_cond_s', 'rho_cond', 'ndcg5_cond', 'top5_cond',
                            'rho_truth', 'ndcg5', 'top5', 'cr', 'viol',
                            'w_redundant', 'w_weak'],
                      ref='game', keyfields=('trial',))
        for m in ('rho_cond_s', 'rho_truth', 'cr'):
            breakdown('实验 C', rows, 'sigma', m)
            breakdown('实验 C', rows, 'mix', m)
            breakdown('实验 C', rows, 'redundancy', m)
            breakdown('实验 C', rows, 'heterogeneity', m)
        breakdown('实验 C', rows, 'redundancy', 'w_redundant')
        breakdown('实验 C', rows, 'sigma', 'w_weak')
        al = [(a, prof) + tuple(finite_mean(r[k] for r in rows if r['arm'] == a
                                                 and r['sigma'] == prof)
                                for k in ('alpha_E', 'alpha_C', 'alpha_S'))
              + (float(np.mean([r['alpha_C'] == 0 for r in rows if r['arm'] == a
                                and r['sigma'] == prof])),
                 float(np.mean([0.0 < r['alpha_E'] < 1.0 for r in rows
                                if r['arm'] == a and r['sigma'] == prof])))
              for a in ('game', 'game_norm', 'game3', 'game_dq')
              for prof in dict.fromkeys(r['sigma'] for r in rows)]
        print('\n-- 实验 C：博弈组合系数（corner = alpha_C 被投影到 0 的比例，'
              'interior = 0 < alpha_E < 1 的比例）')
        print(st.fmt_table(al, ['arm', 'sigma', 'alpha_E', 'alpha_C', 'alpha_S',
                                'corner_rate', 'interior_rate']))

        # alpha 到底有多少可争取的空间：把标定所得与测试集上的最优 alpha 并列。
        oracle = []
        for prof in dict.fromkeys(r['sigma'] for r in rows):
            sub = [r for r in rows if r['sigma'] == prof]
            ora = float(np.nanmean([r['ndcg5_oracle'] for r in sub
                                    if r['arm'] == 'game_dq']))
            a_or = float(np.nanmean([r['alpha_oracle'] for r in sub
                                     if r['arm'] == 'game_dq']))
            for a in ('critic', 'mean_combine', 'entropy', 'game', 'game_dq'):
                v = [r['ndcg5_cond'] for r in sub if r['arm'] == a]
                oracle.append((prof, a, float(np.nanmean(v)), ora,
                               float(np.nanmean(v)) - ora, a_or))
        print('\n-- 实验 C：alpha 的可争取空间（oracle = 测试集上逐单元最优 alpha 的 '
              'ndcg5_cond，gap <= 0）')
        print(st.fmt_table(oracle, ['sigma', 'arm', 'ndcg5_cond', 'oracle',
                                    'gap', 'alpha_oracle']))

    if 'd' in which:
        rows, sweep, lam = exp_d(args)
        print('CSV ->', write_csv('research_1_d_matching.csv', rows))
        print('CSV ->', write_csv('research_1_d_beta_sweep.csv', sweep))
        print('CSV ->', write_csv('research_1_d_lam_sweep.csv', lam))
        for wname in D_WEIGHTS:
            summarize('实验 D（赋权口径 = %s）：需求匹配的完成时间--资源占用 Pareto 权衡' % wname,
                      [r for r in rows if r['weight'] == wname],
                      ['cr', 'cr_p90', 'viol', 'hit', 'over', 'blocked_next',
                       'seq_wait', 'seq_response_p90', 'seq_viol',
                       'seq_throughput', 'seq_drop', 'seq_slowdown'],
                      ref='utility-asym')
        betas = sorted({r['beta'] for r in sweep})
        tab = [(b,) + tuple(float(np.nanmean([r[m] for r in sweep if r['beta'] == b]))
                            for m in ('cr', 'cr_p90', 'viol', 'hit')) for b in betas]
        print('\n-- 实验 D：beta 扫描（beta=1 等价于纯综合得分排序）')
        print(st.fmt_table(tab, ['beta', 'cr', 'cr_p90', 'viol', 'hit']))

        lam_lab = lambda v: '3.3.3 原设定' if v < 0 else 'lam+=%.1f' % v
        grid = [-1.0] + list(LAM_PLUS_GRID)
        tab = [(lam_lab(v),) + tuple(
            float(np.nanmean([r[m] for r in lam if r['lam_plus'] == v]))
            for m in ('cr', 'cr_p90', 'viol', 'hit', 'over', 'under'))
            for v in grid]
        print('\n-- 实验 D：lambda^+ 扫描（lambda^- 保持 U(2,4)；over/under 为选中节点的'
              ' omega 加权过供/欠供量）')
        print(st.fmt_table(tab, ['lam_plus', 'cr', 'cr_p90', 'viol', 'hit',
                                 'over', 'under']))
        summarize('实验 D：lambda^+ 取值的显著性（参照 = 3.3.3 现有设定）',
                  [{**r, 'arm': lam_lab(r['lam_plus'])} for r in lam],
                  ['cr', 'viol', 'hit', 'over'], ref='3.3.3 原设定')

    if 'e' in which:
        checks, rows = exp_e(args)
        print('CSV ->', write_csv('research_1_e_robustness.csv', rows))
        print('\n' + '=' * 78)
        print('实验 E：边界规定与复杂度')
        for name, ok in checks:
            print('  %s  %s' % ('PASS' if ok else 'FAIL', name))
        compact = [r for r in rows if r['kind'] in (
            'sample_size', 'timing', 'timing_calib_alpha',
            'timing_calib_dim', 'timing_base_fit')]
        print(st.fmt_table([(r['kind'], r.get('n', np.nan),
                             r.get('w_l1_vs_full', np.nan),
                             r.get('alpha_E', np.nan),
                             r.get('seconds', np.nan)) for r in compact],
                           ['kind', 'n', 'w_l1_vs_full', 'alpha_E', 'seconds']))
        dist = [{**r, 'arm': r['distance']} for r in rows
                if r['kind'] == 'distance_sensitivity']
        summarize('实验 E：TOPSIS 距离定义的多 seed 敏感性', dist,
                  ['rho_truth', 'ndcg5', 'ndcg5_cond', 'cr', 'viol'],
                  ref='linear', keyfields=('trial',))
        noise = [{**r, 'arm': 'noise=%.2f' % r['noise']} for r in rows
                 if r['kind'] == 'noise_robustness']
        summarize('实验 E：测量噪声与量化敏感性', noise,
                  ['rho_truth', 'ndcg5', 'ndcg5_cond', 'cr', 'viol'],
                  ref='noise=0.00', keyfields=('trial',))
        anchor = [{**r, 'arm': 'anchor=%.2f' % r['anchor_scale']} for r in rows
                  if r['kind'] == 'anchor_sensitivity']
        summarize('实验 E：容量软锚点倍率消融', anchor,
                  ['ndcg5_cond', 'cr', 'viol', 'over', 'under', 'blocked_next'],
                  ref='anchor=1.25', keyfields=('trial',))

        def log_arm(r):
            return 'e=%.2f,c=%.2f,%s' % (
                r['explore'], r['coverage'], 'ipw' if r['ipw'] else 'raw')

        logging = [{**r, 'arm': log_arm(r)} for r in rows
                   if r['kind'] == 'logging_sensitivity']
        summarize('实验 E：行为日志选择偏差敏感性', logging,
                  ['ndcg5_cond', 'cr', 'viol'],
                  ref='e=0.20,c=0.15,raw', keyfields=('trial',))

    if 'f' in which:
        rows = exp_f(args)
        print('CSV ->', write_csv('research_1_f_recovery.csv', rows))
        for prof in dict.fromkeys(r['sigma'] for r in rows):
            sub = [r for r in rows if r['sigma'] == prof]
            sub = cluster_rows(sub, by=('trial', 'arm'))
            summarize('实验 F（离散度档 = %s）：维度配比的可恢复性'
                      '（dim_l1 = 与目标配比的 L1 距离）' % prof, sub,
                      ['dim_l1', 'ndcg5_cond', 'rho_cond_s', 'top5_cond', 'cr'],
                      ref='game', keyfields=('trial',))
        for m in ('dim_l1', 'ndcg5_cond', 'cr'):
            breakdown('实验 F', rows, 'mix', m)
        tab = []
        for prof in dict.fromkeys(r['sigma'] for r in rows):
            for mix in F_MIXES:
                sub = [r for r in rows if r['sigma'] == prof and r['mix'] == mix]
                if not sub:
                    continue

                def col(key, arm=None):
                    v = [r[key] for r in sub if arm is None or r['arm'] == arm]
                    return float(np.nanmean(v)) if v else np.nan

                tab.append((prof, mix, 'target W*', col('W_C_star'),
                            col('W_N_star'), col('W_S_star'), 0.0,
                            col('ndcg5_dim_oracle')))
                for a in ('game', 'game_dq', 'dq_dim', 'equal'):
                    tab.append((prof, mix, a, col('W_C', a), col('W_N', a),
                                col('W_S', a), col('dim_l1', a),
                                col('ndcg5_cond', a)))
        print('\n-- 实验 F：维度配比 W_g（target W* = 测试时刻上决策质量最优的配比；'
              '客观赋权的 W_g 与 mix 无关）')
        print(st.fmt_table(tab, ['sigma', 'mix', 'arm', 'W_C', 'W_N', 'W_S',
                                 'dim_l1', 'ndcg5_cond']))

    print('\n总耗时 %.1f s' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
