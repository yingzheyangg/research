"""research_1_metric.scenario —— 多维算力评价实验的合成场景 + 性能真值模型。

本模块提供三件事:
  1. 异构节点群体 (generate_nodes): 5 种原型 (archetype), 9 个原始指标按对数正态抽样,
     支持 heterogeneity (异质度) 与 redundancy (跨维冗余) 两个旋钮;
  2. 任务群体 (generate_tasks): 4 类负载画像, 附任务侧偏好参数
     (omega / lam_minus / lam_plus / beta) 与硬约束 (hard_requirements);
  3. 真值性能模型 (true_time / true_capability): 显式的 roofline + 传输/IO 部分重叠
     时间模型。它**不是**任何指标的加权线性和, 因此可用来公平评价各类打分方法,
     避免 "用加权和去评价加权和" 的循环论证。

单位约定 (务必一致, 不做隐式换算):
  TOP(10^12 ops) / TOPS -> s;  bit / (bit/s) -> s;  MB / (MB/s) -> s;  GB / (GB/s) -> s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

# ----------------------------------------------------------------------------
# 指标体系 (固定顺序, 下标 0..8)
# ----------------------------------------------------------------------------
INDICATORS = ['c_cpu', 'c_gpu', 'c_npu', 'b_av', 'q_net', 'q_io', 'm_av', 'q_mem', 'd_av']
# Communication contains network transport metrics. q_io is local storage I/O
# throughput and therefore belongs to the storage service dimension.
DIMS = {'C': ['c_cpu', 'c_gpu', 'c_npu'],
        'N': ['b_av', 'q_net'],
        'S': ['q_io', 'm_av', 'q_mem', 'd_av']}
DIRECTIONS = np.ones(9)          # 全部为效益型指标 (+1)
UNITS = {'c_cpu': 'TOPS', 'c_gpu': 'TOPS', 'c_npu': 'TOPS', 'b_av': 'bit/s', 'q_net': 'bit/s',
         'q_io': 'MB/s', 'm_av': 'GB', 'q_mem': 'GB/s', 'd_av': 'GB'}
IDX = {name: i for i, name in enumerate(INDICATORS)}

N_IND = len(INDICATORS)
COMPUTE_INDICATORS = ('c_cpu', 'c_gpu', 'c_npu')

# ----------------------------------------------------------------------------
# 1) 节点生成
# ----------------------------------------------------------------------------
ARCHETYPES = ('cpu_server', 'gpu_cluster', 'npu_edge', 'storage_node', 'balanced')

# 各原型的"典型值" (即对数正态的中位数)。q_net 不独立抽样, 由 b_av 乘效率因子导出,
# 这里只放一个占位典型值 (0.65 * b_av) 便于统一构造 mu 向量与上限。
ARCH_TYPICAL: Dict[str, Dict[str, float]] = {
    'cpu_server':   {'c_cpu': 6.0,  'c_gpu': 0.5,   'c_npu': 0.2,  'b_av': 1.0e10,
                     'q_io': 1200.0,  'm_av': 256.0, 'q_mem': 120.0, 'd_av': 8000.0},
    'gpu_cluster':  {'c_cpu': 4.0,  'c_gpu': 180.0, 'c_npu': 0.5,  'b_av': 2.5e10,
                     'q_io': 3000.0,  'm_av': 512.0, 'q_mem': 900.0, 'd_av': 15000.0},
    'npu_edge':     {'c_cpu': 1.2,  'c_gpu': 0.3,   'c_npu': 60.0, 'b_av': 6.0e8,
                     'q_io': 400.0,   'm_av': 32.0,  'q_mem': 60.0,  'd_av': 500.0},
    'storage_node': {'c_cpu': 3.0,  'c_gpu': 0.2,   'c_npu': 0.1,  'b_av': 1.6e10,
                     'q_io': 5500.0,  'm_av': 128.0, 'q_mem': 90.0,  'd_av': 60000.0},
    'balanced':     {'c_cpu': 4.0,  'c_gpu': 20.0,  'c_npu': 8.0,  'b_av': 8.0e9,
                     'q_io': 1500.0,  'm_av': 192.0, 'q_mem': 200.0, 'd_av': 12000.0},
}
_QNET_EFF_MID = 0.65             # q_net 占位用的平均链路效率

# 对数标准差: 算力类 0.45, 其余 0.35 (再乘 heterogeneity)
LOG_SIGMA = np.array([0.45 if name in COMPUTE_INDICATORS else 0.35 for name in INDICATORS])

# 真实机群的离散程度并不齐一: 同一存储/内存代际使 q_io、q_mem 在节点间几乎不可区分,
# 而加速器代际差异可达两个数量级。'fleet' 档同时收缩这些指标的原型间差异 (shrink)
# 与原型内对数标准差, 用于检验"按离散性赋权"在指标区分能力不均时的表现。
FLEET_LOG_SIGMA = np.array([0.30, 0.60, 0.60, 0.45, 0.45, 0.10, 0.35, 0.12, 0.50])
FLEET_ARCH_SHRINK = np.array([0.80, 1.0, 1.0, 1.0, 1.0, 0.15, 0.70, 0.20, 1.0])
SIGMA_PROFILES = ('uniform', 'fleet')

# 受"节点规模"共同驱动的指标 (制造容量类指标间的自然正相关)
SIZE_DRIVEN = ('c_cpu', 'b_av', 'm_av', 'd_av')
SIZE_LOG_SIGMA = 0.25            # 规模因子 s ~ lognormal(0, 0.25 * heterogeneity)

# 跨维冗余对: (source -> target), 每对跨越两个不同维度
REDUNDANCY_PAIRS = (('c_gpu', 'q_mem'), ('b_av', 'd_av'), ('c_cpu', 'q_io'))

# 物理上限: 每个指标取"各原型典型值最大者"的 50 倍
CAP_FACTOR = 50.0


def _archetype_mu(arch: str) -> np.ndarray:
    """某原型的对数均值向量 mu (9,)。"""
    typ = ARCH_TYPICAL[arch]
    mu = np.empty(N_IND)
    for name in INDICATORS:
        v = typ['b_av'] * _QNET_EFF_MID if name == 'q_net' else typ[name]
        mu[IDX[name]] = np.log(v)
    return mu


MU_BY_ARCH = np.stack([_archetype_mu(a) for a in ARCHETYPES])     # (K, 9)
MU_MEAN = MU_BY_ARCH.mean(axis=0)                                 # (9,) 跨原型对数均值


def _mu_table(sigma_profile: str) -> tuple:
    """returns (MU (K,9), sigma (9,)) for a dispersion profile.

    'fleet' 档把原型间差异按 FLEET_ARCH_SHRINK 向跨原型均值收缩 —— 只压缩指标的
    **区分能力**, 不改变量纲与典型量级, 从而不会顺带改动硬约束可行率。
    """
    if sigma_profile == 'uniform':
        return MU_BY_ARCH, LOG_SIGMA
    if sigma_profile == 'fleet':
        MU = MU_MEAN[None, :] + FLEET_ARCH_SHRINK[None, :] * (MU_BY_ARCH - MU_MEAN[None, :])
        return MU, FLEET_LOG_SIGMA
    raise ValueError(f'unknown sigma_profile: {sigma_profile!r} (expected one of {SIGMA_PROFILES})')


def _caps() -> np.ndarray:
    cap = np.empty(N_IND)
    for name in INDICATORS:
        key = 'b_av' if name == 'q_net' else name
        cap[IDX[name]] = CAP_FACTOR * max(ARCH_TYPICAL[a][key] for a in ARCHETYPES)
    return cap


CAPS = _caps()


def generate_nodes(M, rng, heterogeneity=1.0, redundancy=0.0, archetype_probs=None,
                   sigma_profile='uniform'):
    """returns (X, meta)

    X: float array (M, 9) raw indicator values in the units of UNITS
    meta: dict with 'archetype' (array of str, len M), 'size' (float array len M)

    构造方式: log v = mu[archetype] + sd * w, w 为(可被耦合的)标准正态。
    受规模驱动的指标把共享因子 log(s) 并入其潜变量: sig*z + a*g = sd*w,
    sd = sqrt(sig^2 + a^2) —— 与"先抽样再乘 s"完全等价, 但让 redundancy 的
    潜空间混合在 r=1 时真正退化为确定性单调映射。

    sigma_profile: 'uniform' 各指标离散度接近齐一; 'fleet' 各指标区分能力显著不均
    (同代存储/内存使 q_io、q_mem 近乎不可区分, 加速器差异最大)。
    """
    M = int(M)
    het = float(heterogeneity)
    r = float(np.clip(redundancy, 0.0, 1.0))
    MU, base_sigma = _mu_table(sigma_profile)

    # --- 原型分配 ---
    if archetype_probs is None:
        probs = np.full(len(ARCHETYPES), 1.0 / len(ARCHETYPES))
    else:
        probs = np.asarray(archetype_probs, dtype=float)
        probs = probs / probs.sum()
    k_idx = rng.choice(len(ARCHETYPES), size=M, p=probs)
    arch = np.array([ARCHETYPES[k] for k in k_idx])

    sig = base_sigma * het
    a = SIZE_LOG_SIGMA * het

    # --- 共享规模因子 ---
    g = rng.standard_normal(M)
    size = np.exp(a * g)

    # --- 潜在标准正态 ---
    Z = rng.standard_normal((M, N_IND))
    sd = sig.copy()
    W = Z.copy()
    for name in SIZE_DRIVEN:
        i = IDX[name]
        sd_i = float(np.sqrt(sig[i] ** 2 + a ** 2))
        sd[i] = sd_i
        W[:, i] = (sig[i] * Z[:, i] + a * g) / sd_i if sd_i > 0 else 0.0

    # --- 跨维冗余耦合 (在指数化之前混合潜变量) ---
    for src, tgt in REDUNDANCY_PAIRS:
        i_s, i_t = IDX[src], IDX[tgt]
        W[:, i_t] = np.sqrt(1.0 - r) * W[:, i_t] + np.sqrt(r) * W[:, i_s]

    X = np.exp(MU[k_idx] + sd * W)

    # --- 端到端吞吐必须不超过可用带宽 ---
    eta = rng.uniform(0.40, 0.90, size=M)
    X[:, IDX['q_net']] = X[:, IDX['b_av']] * eta

    # --- 加速器缺失 (精确为 0.0), 但不抹掉原型的看家加速器 ---
    zero_gpu = (rng.random(M) < 0.35) & (arch != 'gpu_cluster')
    zero_npu = (rng.random(M) < 0.60) & (arch != 'npu_edge')
    X[zero_gpu, IDX['c_gpu']] = 0.0
    X[zero_npu, IDX['c_npu']] = 0.0

    X = np.clip(X, 0.0, CAPS)
    return X, {'archetype': arch, 'size': size}


# ----------------------------------------------------------------------------
# 2) 可见性掩码 (节点的静态属性, 不是逐时刻的随机状态)
# ----------------------------------------------------------------------------
ATTRIBUTE_LOGIT_SCALE = 1.2


def public_mask(meta, rng, ratio=0.5, mode='random'):
    """returns bool array (M,), True = node is public to the scheduler.

    mode='random'   : i.i.d. Bernoulli, exactly round(ratio*M) nodes public
                      (choice without replacement)
    mode='attribute': static bias —— 规模越大的节点越可能被公开。
                      按 1.2 * 标准化 log(size) 作为 logit 倾向, 再用 Gumbel top-k
                      做"按 exp(logit) 成比例、不放回"的抽样。
    始终返回恰好 round(ratio*M) (最少 2) 个公开节点, 使各实验臂样本量可比。
    """
    size = np.asarray(meta['size'], dtype=float)
    M = size.shape[0]
    k = int(np.clip(round(float(ratio) * M), 2, M))

    if mode == 'random':
        pick = rng.choice(M, size=k, replace=False)
    elif mode == 'attribute':
        ls = np.log(np.maximum(size, 1e-300))
        std = ls.std()
        z = (ls - ls.mean()) / std if std > 0 else np.zeros_like(ls)
        logit = ATTRIBUTE_LOGIT_SCALE * z
        # Gumbel top-k: argmax_k(logit + Gumbel) 等价于按 exp(logit) 不放回抽样
        u = rng.random(M)
        gumbel = -np.log(-np.log(np.clip(u, 1e-300, 1.0 - 1e-16)))
        pick = np.argsort(-(logit + gumbel))[:k]
    else:
        raise ValueError(f'unknown mode: {mode!r}')

    mask = np.zeros(M, dtype=bool)
    mask[pick] = True
    return mask


# ----------------------------------------------------------------------------
# 3) 任务
# ----------------------------------------------------------------------------
@dataclass
class Task:
    tid: int
    accel_class: str          # 'cpu' | 'gpu' | 'npu'
    work_cpu: float           # TOP (10^12 ops) to be executed on CPU
    work_gpu: float           # TOP on GPU
    work_npu: float           # TOP on NPU
    bits_in: float            # bit, input volume to move to the node
    bits_out: float           # bit, result volume returned
    io_mb: float              # MB of file/IO traffic
    mem_traffic: float        # GB of memory traffic (drives the roofline term)
    mem_req: float            # GB, hard minimum available memory
    disk_req: float           # GB, hard minimum available disk
    deadline: float           # s, relative deadline D_j
    lam_minus: dict           # {indicator: float} under-supply penalty
    lam_plus: dict            # {indicator: float} over-supply penalty
    omega: dict               # {indicator: float}, sums to 1 over its keys
    beta: float               # weight on generic node score vs demand match
    profile: str = ''         # 便于分组统计的画像名 (不参与真值计算)


PROFILES = ('cpu_batch', 'gpu_train', 'npu_infer', 'data_etl')

TASK_LOG_SIGMA = 0.4          # 各数值字段围绕中位数的对数标准差

# 每个画像的中位数需求 + 任务侧偏好权重 (omega 只覆盖该画像真正吃紧的指标子集)
PROFILE_SPECS: Dict[str, dict] = {
    'cpu_batch': dict(
        accel='cpu', work_cpu=400.0, work_gpu=0.0, work_npu=0.0,
        bits_in=8e9, bits_out=8e8, io_mb=2000.0, mem_traffic=300.0,
        mem_req=16.0, disk_req=100.0, deadline=900.0,
        omega={'c_cpu': 0.45, 'q_mem': 0.20, 'q_io': 0.15, 'm_av': 0.10, 'b_av': 0.10}),
    'gpu_train': dict(
        accel='gpu', work_cpu=20.0, work_gpu=20000.0, work_npu=0.0,
        bits_in=2e11, bits_out=4e9, io_mb=20000.0, mem_traffic=9000.0,
        mem_req=96.0, disk_req=800.0, deadline=6000.0,
        omega={'c_gpu': 0.35, 'q_mem': 0.20, 'b_av': 0.20, 'm_av': 0.15, 'd_av': 0.10}),
    'npu_infer': dict(
        accel='npu', work_cpu=5.0, work_gpu=0.0, work_npu=900.0,
        bits_in=4e8, bits_out=4e8, io_mb=100.0, mem_traffic=60.0,
        mem_req=8.0, disk_req=20.0, deadline=60.0,
        omega={'c_npu': 0.50, 'q_net': 0.20, 'b_av': 0.15, 'q_mem': 0.10, 'm_av': 0.05}),
    'data_etl': dict(
        accel='cpu', work_cpu=60.0, work_gpu=0.0, work_npu=0.0,
        bits_in=3e11, bits_out=6e10, io_mb=120000.0, mem_traffic=800.0,
        mem_req=24.0, disk_req=4000.0, deadline=3000.0,
        omega={'q_io': 0.35, 'b_av': 0.25, 'q_net': 0.15, 'd_av': 0.15, 'c_cpu': 0.10}),
}

_NUMERIC_FIELDS = ('work_cpu', 'work_gpu', 'work_npu', 'bits_in', 'bits_out',
                   'io_mb', 'mem_traffic', 'mem_req', 'disk_req', 'deadline')


def generate_tasks(J, rng, mix='mixed'):
    """returns list[Task]. mix in {'mixed','cpu_batch','gpu_train','npu_infer','data_etl'}"""
    J = int(J)
    if mix == 'mixed':
        names = [PROFILES[i % len(PROFILES)] for i in range(J)]   # 均衡混合
    elif mix in PROFILE_SPECS:
        names = [mix] * J
    else:
        raise ValueError(f'unknown mix: {mix!r}')

    tasks: List[Task] = []
    for tid, pname in enumerate(names):
        spec = PROFILE_SPECS[pname]
        # 各数值字段独立对数正态抖动; 恰为 0 的字段保持 0
        vals = {}
        for f in _NUMERIC_FIELDS:
            med = float(spec[f])
            vals[f] = 0.0 if med == 0.0 else med * float(np.exp(TASK_LOG_SIGMA * rng.standard_normal()))

        # 任务侧偏好: omega 归一化; lam 对全部 9 个指标给值 (便于下游统一索引)
        raw_w = spec['omega']
        tot = float(sum(raw_w.values()))
        omega = {k: v / tot for k, v in raw_w.items()}
        lam_minus = {name: float(rng.uniform(2.0, 4.0)) for name in INDICATORS}
        lam_plus = {name: float(rng.uniform(0.2, 0.6)) for name in INDICATORS}

        tasks.append(Task(tid=tid, accel_class=spec['accel'], lam_minus=lam_minus,
                          lam_plus=lam_plus, omega=omega,
                          beta=float(rng.uniform(0.3, 0.7)), profile=pname, **vals))
    return tasks


_ACCEL_TO_IND = {'cpu': 'c_cpu', 'gpu': 'c_gpu', 'npu': 'c_npu'}


def hard_requirements(task):
    """returns (kplus, kminus) where kplus is {indicator: d_min} in RAW units and
    kminus is {indicator: d_max}.

    kplus 含 m_av: mem_req, d_av: disk_req, 以及 accel_class 对应的算力指标下限:
    该器件工作量 / 截止期 * 0.01 (宽松但非平凡的地板)。kminus 对这些画像为空。
    """
    kplus = {'m_av': float(task.mem_req), 'd_av': float(task.disk_req)}
    name = _ACCEL_TO_IND[task.accel_class]
    work = {'c_cpu': task.work_cpu, 'c_gpu': task.work_gpu, 'c_npu': task.work_npu}[name]
    if work > 0.0 and task.deadline > 0.0:
        kplus[name] = 0.01 * float(work) / float(task.deadline)
    return kplus, {}


def compatible_mask(X, task):
    """Task/hardware compatibility mask used by the hard candidate filter.

    The compact synthetic schema has no separate hardware-type column, so a
    node is compatible with an accelerator task when the required accelerator
    indicator is strictly positive.  This is the observable equivalent of
    the chapter's g_ij flag; accelerator capacity floors remain in
    ``hard_requirements``.
    """
    X = np.asarray(X, dtype=float)
    name = _ACCEL_TO_IND[task.accel_class]
    return X[:, IDX[name]] > 0.0


# ----------------------------------------------------------------------------
# 4) 真值模型 (科学核心: 非线性、非加权和)
# ----------------------------------------------------------------------------
def true_time(x, task, eps=1e-12):
    """真实完成时间 (s)。x: raw indicator vector (9,)。硬不可行返回 np.inf。

    t_dev  = sum_r work_r / x[c_r]                 (work_r == 0 的项跳过)
    t_mem  = mem_traffic / x[q_mem]
    t_comp = max(t_dev, t_mem) + 0.3 * min(t_dev, t_mem)     # roofline 式部分重叠
    t_xfer = (bits_in + bits_out) / min(x[b_av], x[q_net])
    t_io   = io_mb / x[q_io]
    return t_xfer + max(t_comp, t_io) + 0.2 * min(t_comp, t_io)
    """
    x = np.asarray(x, dtype=float)

    # --- 硬约束 ---
    if x[IDX['m_av']] < task.mem_req or x[IDX['d_av']] < task.disk_req:
        return np.inf
    works = ((task.work_cpu, 'c_cpu'), (task.work_gpu, 'c_gpu'), (task.work_npu, 'c_npu'))
    for w, name in works:
        if w > 0.0 and x[IDX[name]] <= 0.0:
            return np.inf

    t_dev = 0.0
    for w, name in works:
        if w > 0.0:
            t_dev += w / (x[IDX[name]] + eps)
    t_mem = task.mem_traffic / (x[IDX['q_mem']] + eps)
    t_comp = max(t_dev, t_mem) + 0.3 * min(t_dev, t_mem)

    t_xfer = (task.bits_in + task.bits_out) / (min(x[IDX['b_av']], x[IDX['q_net']]) + eps)
    t_io = task.io_mb / (x[IDX['q_io']] + eps)

    return t_xfer + max(t_comp, t_io) + 0.2 * min(t_comp, t_io)


def true_time_matrix(X, tasks):
    """returns (M, J) float array of true_time, np.inf where infeasible"""
    X = np.asarray(X, dtype=float)
    M, J = X.shape[0], len(tasks)
    if J == 0:
        return np.empty((M, 0), dtype=float)

    # The scalar true_time() remains the reference implementation.  This
    # vectorized form preserves its roofline, transfer, I/O, and hard-feasibility
    # semantics while avoiding an O(M*J) Python loop in large benchmark runs.
    eps = 1e-12
    mem_req = np.asarray([task.mem_req for task in tasks], dtype=float)
    disk_req = np.asarray([task.disk_req for task in tasks], dtype=float)
    feasible = ((X[:, IDX['m_av'], None] >= mem_req[None, :]) &
                (X[:, IDX['d_av'], None] >= disk_req[None, :]))

    t_dev = np.zeros((M, J), dtype=float)
    for name in ('c_cpu', 'c_gpu', 'c_npu'):
        work = np.asarray([getattr(task, f'work_{name[2:]}') for task in tasks],
                          dtype=float)
        denom = X[:, IDX[name], None] + eps
        t_dev += work[None, :] / denom
        feasible &= ((work[None, :] <= 0.0) |
                     (X[:, IDX[name], None] > 0.0))

    q_mem = X[:, IDX['q_mem'], None] + eps
    t_mem = np.asarray([task.mem_traffic for task in tasks], dtype=float)[None, :] / q_mem
    t_comp = np.maximum(t_dev, t_mem) + 0.3 * np.minimum(t_dev, t_mem)

    b_av = X[:, IDX['b_av'], None]
    q_net = X[:, IDX['q_net'], None]
    bits = np.asarray([task.bits_in + task.bits_out for task in tasks], dtype=float)
    t_xfer = bits[None, :] / (np.minimum(b_av, q_net) + eps)

    io = np.asarray([task.io_mb for task in tasks], dtype=float)
    t_io = io[None, :] / (X[:, IDX['q_io'], None] + eps)
    T = t_xfer + np.maximum(t_comp, t_io) + 0.2 * np.minimum(t_comp, t_io)
    return np.where(feasible, T, np.inf)


def true_capability(X, tasks):
    """节点真实通用算力 ground truth, 与任何加权方案无关。

    T = true_time_matrix(X, tasks); 对每个任务 j 取可行节点上的最优时间 Tmin_j
    (无任何可行节点的任务跳过); ratio[i,j] = Tmin_j / T[i,j], 不可行处为 0.0;
    返回 ratio 在任务维上的均值 (M,), 取值落在 (0,1]。
    注: 若某节点对**所有**任务都硬不可行, 其真值必然为 0.0 —— 混合任务集下不会出现,
    但用单一画像 (mix='gpu_train' 等) 时可能出现, 属预期语义。
    """
    T = true_time_matrix(X, tasks)
    feasible = np.isfinite(T)
    valid_j = feasible.any(axis=0)                 # 至少一个节点可行的任务
    if not valid_j.any():
        return np.zeros(T.shape[0])
    Tv = T[:, valid_j]
    tmin = np.where(np.isfinite(Tv), Tv, np.inf).min(axis=0)      # (Jv,)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(np.isfinite(Tv), tmin[None, :] / Tv, 0.0)
    ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    return ratio.mean(axis=1)


def true_deadline_ok(X, tasks):
    """returns (M,J) bool: true_time <= task.deadline"""
    T = true_time_matrix(X, tasks)
    D = np.array([t.deadline for t in tasks], dtype=float)[None, :]
    return T <= D


# ----------------------------------------------------------------------------
# 5) 自检
# ----------------------------------------------------------------------------
def _pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _pair_correlations(M, seed, redundancy):
    """返回三对冗余指标的 Pearson 相关: 原始值(混合原型) 与 组内去均值 log 残差。"""
    rng = np.random.default_rng(seed)
    X, meta = generate_nodes(M, rng, redundancy=redundancy)
    out = {}
    for src, tgt in REDUNDANCY_PAIRS:
        i_s, i_t = IDX[src], IDX[tgt]
        keep = (X[:, i_s] > 0) & (X[:, i_t] > 0)
        xs, xt = X[keep, i_s], X[keep, i_t]
        pooled = _pearson(xs, xt)
        ls, lt = np.log(xs), np.log(xt)
        arch = meta['archetype'][keep]
        for a in ARCHETYPES:                       # 去掉原型间均值差, 只看组内耦合
            m = arch == a
            if m.sum() > 1:
                ls[m] -= ls[m].mean()
                lt[m] -= lt[m].mean()
        out[(src, tgt)] = (pooled, _pearson(ls, lt))
    return out


if __name__ == '__main__':
    SEED = 20260901
    rng = np.random.default_rng(SEED)
    X, meta = generate_nodes(200, rng)
    tasks = generate_tasks(50, rng, mix='mixed')

    print(f'nodes = {X.shape[0]}, tasks = {len(tasks)}, seed = {SEED}')
    print('archetype counts:',
          {a: int((meta['archetype'] == a).sum()) for a in ARCHETYPES})

    print('\n--- raw indicator min / median / max ---')
    print(f"{'indicator':<10}{'unit':<8}{'min':>12}{'median':>12}{'max':>12}   zeros")
    for name in INDICATORS:
        col = X[:, IDX[name]]
        print(f'{name:<10}{UNITS[name]:<8}{col.min():>12.4g}{np.median(col):>12.4g}'
              f'{col.max():>12.4g}   {int((col == 0).sum())}')

    T = true_time_matrix(X, tasks)
    feas = float(np.isfinite(T).mean())
    print(f'\nhard-feasible (node,task) fraction = {feas:.4f}')
    for p in PROFILES:
        cols = [j for j, t in enumerate(tasks) if t.profile == p]
        print(f'  {p:<10} feasible = {float(np.isfinite(T[:, cols]).mean()):.4f}  (J={len(cols)})')
    assert 0.05 < feas < 0.95, f'feasible fraction {feas} out of (0.05, 0.95)'

    ok = true_deadline_ok(X, tasks)
    print(f'deadline-met (node,task) fraction  = {float(ok.mean()):.4f}')

    print('\n--- redundancy pair Pearson correlation (M=4000) ---')
    lo = _pair_correlations(4000, SEED + 1, 0.0)
    hi = _pair_correlations(4000, SEED + 1, 0.9)
    print(f"{'pair':<18}{'raw r=0':>10}{'raw r=0.9':>11}{'log-resid r=0':>15}{'log-resid r=0.9':>17}")
    for pair in REDUNDANCY_PAIRS:
        (p0, r0), (p9, r9) = lo[pair], hi[pair]
        label = f'{pair[0]}->{pair[1]}'
        print(f'{label:<18}{p0:>10.3f}{p9:>11.3f}{r0:>15.3f}{r9:>17.3f}')
        assert r9 > r0 + 0.3, f'{label}: log-residual corr did not clearly increase'
        assert p9 > p0 + 0.05, f'{label}: raw corr did not increase'

    cap = true_capability(X, tasks)
    print(f'\ntrue_capability: min={cap.min():.4f} mean={cap.mean():.4f} max={cap.max():.4f}')
    assert cap.shape == (X.shape[0],)
    assert np.all(cap > 0.0) and np.all(cap <= 1.0), 'true_capability outside (0,1]'
    best = int(np.argmax(cap))
    print(f'  best node #{best} ({meta["archetype"][best]}), worst node '
          f'#{int(np.argmin(cap))} ({meta["archetype"][int(np.argmin(cap))]})')

    # 可见性掩码: 属性偏置下公开节点应系统性偏大
    m_rand = public_mask(meta, np.random.default_rng(SEED + 2), 0.5, 'random')
    m_attr = public_mask(meta, np.random.default_rng(SEED + 2), 0.5, 'attribute')
    print(f'\npublic_mask: random {int(m_rand.sum())} public, mean size '
          f'{meta["size"][m_rand].mean():.3f} vs {meta["size"][~m_rand].mean():.3f}')
    print(f'public_mask: attribute {int(m_attr.sum())} public, mean size '
          f'{meta["size"][m_attr].mean():.3f} vs {meta["size"][~m_attr].mean():.3f}')
    assert meta['size'][m_attr].mean() > meta['size'][~m_attr].mean()

    kp, km = hard_requirements(tasks[1])
    print(f'\nhard_requirements(tasks[1]={tasks[1].profile}): kplus='
          f'{ {k: round(v, 6) for k, v in kp.items()} }, kminus={km}')
    print('\nSELF-CHECK PASSED')
