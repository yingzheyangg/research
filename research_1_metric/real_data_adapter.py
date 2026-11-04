"""Load unified testbed CSV files into the experiment's sparse calibration API.

This adapter is for jointly observed nine-indicator testbed data. Public traces
with only a subset of indicators should be evaluated separately rather than
joined across unrelated machines or timestamps.
"""

import argparse
import csv

import numpy as np

from . import core
from . import scenario as sc
from .scenario import INDICATORS, Task


TASK_NUMERIC = ('work_cpu', 'work_gpu', 'work_npu', 'bits_in', 'bits_out',
                'io_mb', 'mem_traffic', 'mem_req', 'disk_req', 'deadline')


def read_rows(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def require_columns(rows, required, label):
    if not rows:
        raise ValueError('%s 为空' % label)
    missing = set(required) - set(rows[0])
    if missing:
        raise ValueError('%s 缺少列: %s' % (label, ', '.join(sorted(missing))))


def parse_bool(value):
    value = str(value).strip().lower()
    if value in ('1', 'true', 'yes', 'y'):
        return True
    if value in ('0', 'false', 'no', 'n'):
        return False
    raise ValueError('无法解析布尔值: %r' % value)


def load_snapshot(path, timestamp=None):
    rows = read_rows(path)
    require_columns(rows, ('timestamp', 'node_id', 'public', *INDICATORS), '节点表')
    times = sorted({r['timestamp'] for r in rows})
    chosen = times[-1] if timestamp is None else str(timestamp)
    rows = [r for r in rows if r['timestamp'] == chosen]
    if not rows:
        raise ValueError('节点表中没有 timestamp=%r' % chosen)
    rows.sort(key=lambda r: r['node_id'])
    node_ids = [r['node_id'] for r in rows]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError('同一快照中 node_id 必须唯一')
    X = np.asarray([[float(r[name]) for name in INDICATORS] for r in rows], dtype=float)
    if not np.all(np.isfinite(X)) or np.any(X < 0):
        raise ValueError('九指标必须为有限非负数')
    public = np.asarray([parse_bool(r['public']) for r in rows], dtype=bool)
    return X, public, tuple(node_ids), chosen


def load_tasks(path):
    rows = read_rows(path)
    require_columns(rows, ('task_id', 'profile', *TASK_NUMERIC), '任务表')
    task_ids, tasks = [], []
    for tid, row in enumerate(rows):
        task_id = row['task_id']
        profile = row['profile']
        if profile not in sc.PROFILE_SPECS:
            raise ValueError('未知任务画像 %r' % profile)
        if task_id in task_ids:
            raise ValueError('task_id 必须唯一: %r' % task_id)
        spec = sc.PROFILE_SPECS[profile]
        omega_raw = spec['omega']
        omega_sum = float(sum(omega_raw.values()))
        omega = {name: value / omega_sum for name, value in omega_raw.items()}
        values = {name: float(row[name]) for name in TASK_NUMERIC}
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError('任务 %r 含非法数值' % task_id)
        beta = float(row.get('beta') or 0.5)
        accel = row.get('accel_class') or spec['accel']
        if not 0 <= beta <= 1 or accel not in ('cpu', 'gpu', 'npu'):
            raise ValueError('任务 %r 的 beta 或 accel_class 非法' % task_id)
        tasks.append(Task(
            tid=tid, accel_class=accel,
            lam_minus={name: 3.0 for name in INDICATORS},
            lam_plus={name: 0.4 for name in INDICATORS},
            omega=omega, beta=beta, profile=profile, **values))
        task_ids.append(task_id)
    return tuple(tasks), tuple(task_ids)


def load_calibration(node_path, task_path, execution_path, timestamp=None,
                     ipw=False):
    X, public, node_ids, chosen = load_snapshot(node_path, timestamp=timestamp)
    tasks, task_ids = load_tasks(task_path)
    rows = read_rows(execution_path)
    require_columns(rows, ('task_id', 'node_id', 'completion_time'), '执行日志')
    node_index = {value: i for i, value in enumerate(node_ids)}
    task_index = {value: j for j, value in enumerate(task_ids)}
    samples = {}
    prop_samples = {}
    ignored = 0
    for row in rows:
        key = (node_index.get(row['node_id']), task_index.get(row['task_id']))
        if None in key or (key[0] is not None and not public[key[0]]):
            ignored += 1
            continue
        value = float(row['completion_time'])
        if not np.isfinite(value) or value <= 0:
            raise ValueError('completion_time 必须为有限正数')
        samples.setdefault(key, []).append(value)
        if row.get('propensity') not in (None, ''):
            p = float(row['propensity'])
            if not 0 < p <= 1:
                raise ValueError('propensity 必须在 (0,1]')
            prop_samples.setdefault(key, []).append(p)
    T = np.full((len(node_ids), len(task_ids)), np.nan)
    observed = np.zeros(T.shape, dtype=bool)
    propensity = np.ones(T.shape, dtype=float)
    for key, values in samples.items():
        T[key] = float(np.median(values))
        observed[key] = True
        if key in prop_samples:
            propensity[key] = float(np.mean(prop_samples[key]))
    eligible = int((observed.sum(axis=0) >= 3).sum())
    rec = core.CalibRecords(
        X=X, pub=public, tasks=tasks, T=T, observed=observed,
        propensity=propensity, ipw=bool(ipw))
    report = {'timestamp': chosen, 'nodes': len(node_ids),
              'public_nodes': int(public.sum()), 'tasks': len(task_ids),
              'observations': int(observed.sum()),
              'eligible_tasks': eligible, 'ignored_log_rows': ignored}
    return rec, report


def main():
    parser = argparse.ArgumentParser(description='验证并载入统一测试床 CSV')
    parser.add_argument('--nodes', required=True, help='节点快照 CSV')
    parser.add_argument('--tasks', required=True, help='任务模板 CSV')
    parser.add_argument('--executions', required=True, help='实际执行日志 CSV')
    parser.add_argument('--timestamp', help='节点快照时间；默认取排序后的最后时刻')
    parser.add_argument('--ipw', action='store_true', help='启用截断 IPW 敏感性口径')
    args = parser.parse_args()
    _, report = load_calibration(args.nodes, args.tasks, args.executions,
                                 timestamp=args.timestamp, ipw=args.ipw)
    for key, value in report.items():
        print('%-18s %s' % (key, value))
    if report['eligible_tasks'] == 0:
        raise SystemExit('没有任务模板在至少三个节点上留下实际执行记录，无法标定 NDCG')


if __name__ == '__main__':
    main()
