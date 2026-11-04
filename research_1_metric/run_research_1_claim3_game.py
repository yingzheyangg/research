"""Frozen protocol: original game versus validation-calibrated robust combination.

The new minimax selector is supervised robust calibration, NOT a new game-theoretic
solution. Full synthetic validation outcomes are available to all calibrated arms.
Existing claim3_game results are preserved; this runner writes claim3_robust_v1.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import core, scenario as sc, stats as st
from .run_research_1 import ENG_BOUNDS, Trial, perturb, reversal_rate

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'results/publication/claim3_robust_v1'
METHODS = ('entropy', 'critic', 'game_raw', 'mean_combine', 'equal',
           'game_robust', 'mean_risk', 'val_single')
BASE = {'entropy': 'entropy', 'critic': 'critic', 'game_raw': 'game',
        'mean_combine': 'mean_combine', 'equal': 'equal'}
# Operational parameter names, not claims of measured correlations or conflicts.
REGIMES = {
    'high_dispersion_redundancy': dict(sigma_profile='uniform', heterogeneity=1.4, redundancy=.9, mix='mixed'),
    'low_contrast_fleet': dict(sigma_profile='fleet', heterogeneity=1., redundancy=0., mix='mixed'),
    'gpu_workload': dict(sigma_profile='uniform', heterogeneity=1., redundancy=.5, mix='gpu_train'),
    'mixed_heterogeneous': dict(sigma_profile='uniform', heterogeneity=1.4, redundancy=.5, mix='mixed'),
}
GRID = np.linspace(0., 1., 21)


def cvar(values, level=.9):
    """Empirical upper-tail expected shortfall with fractional boundary mass."""
    v = np.asarray(values, float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('CVaR requires finite, nonempty observations')
    if not 0 <= level < 1:
        raise ValueError('invalid CVaR level')
    v = np.sort(v)[::-1]
    mass = len(v) * (1 - level)
    whole = int(np.floor(mass))
    fraction = mass - whole
    return float((v[:whole].sum() + (fraction * v[whole] if whole < len(v) else 0)) / mass)


def prepare(X, public, tasks):
    """Shared candidate/time/match cache; no method-specific information."""
    active = np.ones(core.K, bool)
    Z = core.normalize(X, *ENG_BOUNDS, active=active)
    T = sc.true_time_matrix(X, tasks)
    entries = []
    for j, task in enumerate(tasks):
        ids = np.flatnonzero(core.feasible_mask(X, task, public))
        if not len(ids):
            entries.append(None)
            continue
        if not np.isfinite(T[ids, j]).all():
            raise ValueError('candidate/time feasibility disagreement')
        theta = core.demand_anchor(task, *ENG_BOUNDS, active=active)
        match = core.match_score(Z, theta, task, active, mode='asymmetric')[ids]
        entries.append((ids, T[ids, j], match, task.beta, task.deadline))
    return {'Z': Z, 'tasks': tasks, 'entries': entries, 'public': public}


def evaluate(weights, env, rule='score_only', ranking=False):
    scores = core.topsis(env['Z'], weights, np.ones(core.K, bool), ideal='frozen', distance='linear')
    rows = []
    for j, entry in enumerate(env['entries']):
        base = {'task': j, 'profile': env['tasks'][j].profile}
        if entry is None:
            rows.append({**base, 'valid': 0, 'candidate_count': 0, 'selected_node': -1,
                         'regret': np.nan, 'violation': np.nan, 'selected_time': np.nan,
                         'best_time': np.nan, 'ndcg5': np.nan, 'top5': np.nan})
            continue
        ids, times, match, beta, deadline = entry
        utility = scores[ids] if rule == 'score_only' else core.rank_utility(scores[ids], match, beta)
        if not np.isfinite(utility).all():
            raise ValueError('nonfinite scores on feasible candidates')
        chosen = int(np.argmax(utility))
        best = float(times.min())
        rows.append({**base, 'valid': 1, 'candidate_count': len(ids), 'selected_node': int(ids[chosen]),
                     'regret': float(times[chosen] / best - 1), 'violation': int(times[chosen] > deadline),
                     'selected_time': float(times[chosen]), 'best_time': best,
                     'ndcg5': st.ndcg_at_k(best / times, utility, 5) if ranking else np.nan,
                     'top5': st.topk_overlap(best / times, utility, 5) if ranking else np.nan})
    return rows


def risk(rows):
    v = [r for r in rows if r['valid']]
    if not v:
        raise ValueError('empty validation/test stratum; do not silently omit')
    regrets = np.array([r['regret'] for r in v])
    return dict(mean_regret=float(regrets.mean()), cvar90=cvar(regrets),
                p50=float(np.quantile(regrets, .5)), p90=float(np.quantile(regrets, .9)),
                p99=float(np.quantile(regrets, .99)), violation=float(np.mean([r['violation'] for r in v])),
                empty_rate=1-len(v)/len(rows), valid_tasks=len(v))


def choose(curve, objective):
    """Strict lexicographic choice; ties prefer alpha nearest 0.5 then smaller alpha."""
    second = 'mean_regret' if objective == 'worst_cvar90' else 'worst_cvar90'
    return min(curve, key=lambda r: (r[objective], r[second], r['violation'], abs(r['alpha']-.5), r['alpha']))['alpha']


def select(validation):
    curve, base_curves = [], []
    for alpha in GRID:
        results = [risk(evaluate(alpha * e['weights']['entropy'] + (1-alpha) * e['weights']['critic'], e['validation']))
                   for e in validation]
        curve.append(dict(alpha=float(alpha), worst_cvar90=max(r['cvar90'] for r in results),
                          mean_regret=float(np.mean([r['mean_regret'] for r in results])),
                          violation=float(np.mean([r['violation'] for r in results]))))
    for method in BASE:
        results = [risk(evaluate(e['weights'][method], e['validation'])) for e in validation]
        base_curves.append(dict(method=method, worst_cvar90=max(r['cvar90'] for r in results),
                                mean_regret=float(np.mean([r['mean_regret'] for r in results])),
                                violation=float(np.mean([r['violation'] for r in results]))))
    single = min(base_curves, key=lambda r: (r['worst_cvar90'], r['mean_regret'], r['violation'], list(BASE).index(r['method'])))['method']
    return choose(curve, 'worst_cvar90'), choose(curve, 'mean_regret'), single, curve, base_curves


def run(trials, nodes, tasks, reps, seed_base):
    task_data, fits, stability, curves, diagnostics = [], [], [], [], []
    for trial in range(trials):
        envs = []
        for k, (regime, cfg) in enumerate(REGIMES.items()):
            seed = seed_base + 100 * trial + k
            tr = Trial(seed, M=nodes, ratio=.5, mask_mode='attribute', n_tr=8, n_te=1,
                       j_eval=1, j_task=1, j_cal=1, **cfg)
            Z = core.normalize(tr.X_tr[tr.pub_tr], *ENG_BOUNDS)
            weights, info = {}, {}
            for method, impl in BASE.items():
                weights[method], info[method] = core.compute_weights(Z, np.ones(core.K, bool), impl)
            # Independent snapshots/task streams. Validation snapshot is not in X_tr.
            validation = prepare(perturb(tr.X_base, np.random.default_rng(seed+1000000)), tr.pub,
                                 sc.generate_tasks(tasks, np.random.default_rng(seed+2000000), mix=cfg['mix']))
            envs.append(dict(regime=regime, cfg=cfg, tr=tr, seed=seed, weights=weights, info=info, validation=validation))
            corr = np.corrcoef(Z, rowvar=False)
            diagnostics.append(dict(trial=trial, regime=regime, mean_sd=float(Z.std(axis=0).mean()),
                                    mean_abs_corr=float(np.abs(corr[np.triu_indices(core.K,1)]).mean()),
                                    weight_gap=float(np.abs(weights['entropy']-weights['critic']).sum())))
        # The selector has access to validation data only; no test cache exists yet.
        robust_alpha, mean_alpha, single, curve, base_curve = select(envs)
        curves.extend(dict(trial=trial, kind='alpha_grid', **r) for r in curve)
        curves.extend(dict(trial=trial, kind='base_selector', **r) for r in base_curve)
        for e in envs:
            tr, seed, regime = e['tr'], e['seed'], e['regime']
            weights, info = e['weights'], e['info']
            for method, alpha in [('game_robust', robust_alpha), ('mean_risk', mean_alpha)]:
                weights[method] = alpha * weights['entropy'] + (1-alpha) * weights['critic']
                info[method] = {'alpha_E': alpha, 'alpha_C': 1-alpha}
            weights['val_single'] = weights[single].copy()
            info['val_single'] = dict(info[single])
            Xtest = perturb(tr.X_base, np.random.default_rng(seed+3000000))
            # ETL profile is absent from selection as a dedicated suite. It can occur
            # inside mixed; this is a held-out mixture shift, not a never-seen task.
            test_envs = {
                'id': prepare(Xtest, tr.pub, sc.generate_tasks(tasks, np.random.default_rng(seed+4000000), mix=e['cfg']['mix'])),
                'etl_shift': prepare(Xtest, tr.pub, sc.generate_tasks(tasks, np.random.default_rng(seed+5000000), mix='data_etl')),
            }
            for method in METHODS:
                w = weights[method]
                assert np.all(w >= 0) and np.isclose(w.sum(), 1.)
                alpha = info[method].get('alpha_E', np.nan)
                fits.append(dict(trial=trial, regime=regime, method=method, alpha_E=alpha,
                                 alpha_C=info[method].get('alpha_C', np.nan),
                                 selected_base=single if method=='val_single' else '',
                                 alpha_interior=int(np.isfinite(alpha) and .2<=alpha<=.8),
                                 w_l1_entropy=float(np.abs(w-weights['entropy']).sum()),
                                 w_l1_critic=float(np.abs(w-weights['critic']).sum()),
                                 **{f'w_{name}':float(v) for name,v in zip(sc.INDICATORS,w)}))
                for split, test in test_envs.items():
                    for rule in ('score_only','utility'):
                        task_data.extend(dict(trial=trial, regime=regime, split=split, method=method, rule=rule, **r)
                                         for r in evaluate(w, test, rule, ranking=True))
            # Resample nodes with complete temporal blocks, shared by all methods.
            ids = np.flatnonzero(tr.pub)
            rng = np.random.default_rng(seed+6000000)
            testZ = test_envs['id']['Z']
            full_scores = {m:core.topsis(testZ,weights[m],np.ones(core.K,bool)) for m in METHODS}
            for rep in range(reps):
                sampled = rng.choice(ids, len(ids), replace=True)
                sample = np.vstack([snap[sampled] for snap in tr.snap_tr])
                zs = core.normalize(sample, *ENG_BOUNDS)
                wb = {m:core.compute_weights(zs,np.ones(core.K,bool),impl)[0] for m,impl in BASE.items()}
                wb['game_robust'] = robust_alpha*wb['entropy']+(1-robust_alpha)*wb['critic']
                wb['mean_risk'] = mean_alpha*wb['entropy']+(1-mean_alpha)*wb['critic']
                wb['val_single'] = wb[single]
                for method in METHODS:
                    score = core.topsis(testZ,wb[method],np.ones(core.K,bool))
                    stability.append(dict(trial=trial, regime=regime, method=method, replicate=rep,
                                          weight_l1=float(np.abs(wb[method]-weights[method]).sum()),
                                          rank_reversal=reversal_rate(score[ids],full_scores[method][ids])))
        print(f'claim3 robust trial {trial+1}/{trials}', flush=True)
    return task_data, fits, stability, curves, diagnostics


def summarize(rows):
    d = pd.DataFrame(rows)
    results = []
    for key, q in d.groupby(['trial','regime','split','method','rule'],sort=False):
        results.append(dict(zip(['trial','regime','split','method','rule'],key), **risk(q.to_dict('records')),
                            ndcg5=float(q.loc[q.valid==1,'ndcg5'].mean()), top5=float(q.loc[q.valid==1,'top5'].mean())))
    return pd.DataFrame(results)


def paired_tests(summary):
    records=[]
    metrics=['mean_regret','cvar90','p90','p99','violation','ndcg5']
    for (split,rule), q in summary.groupby(['split','rule']):
        macro=q.groupby(['trial','method'])[metrics].mean()
        macro['worst_cvar90']=q.groupby(['trial','method']).cvar90.max()
        for target in ('game_raw','game_robust'):
            for baseline in METHODS:
                if baseline==target: continue
                for metric in [*metrics,'worst_cvar90']:
                    v=macro[metric].unstack('method')
                    a,b=v[target].to_numpy(),v[baseline].to_numpy()
                    # Do not promote floating point round-off into significance.
                    b=np.where(np.isclose(a,b,rtol=1e-10,atol=1e-12),a,b)
                    r=st.paired_summary(a,b,rng=20261012,n_boot=4000,higher_is_better=metric=='ndcg5')
                    records.append(dict(split=split,rule=rule,target=target,baseline=baseline,
                                        metric=metric,n_trials=len(a),**r))
    out=pd.DataFrame(records)
    # One declared family for all comparisons within each split and scoring rule.
    out['p_holm']=np.nan
    for _,q in out.groupby(['split','rule']):
        out.loc[q.index,'p_holm']=[r['p_adj'] for r in st.holm(q.p.to_list())]
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=30)
    p.add_argument('--nodes',type=int,default=300)
    p.add_argument('--tasks',type=int,default=100)
    p.add_argument('--bootstrap-reps',type=int,default=20)
    p.add_argument('--seed-base',type=int,default=241000)
    p.add_argument('--output',type=Path,default=OUTPUT)
    a=p.parse_args()
    if min(a.trials,a.nodes,a.tasks,a.bootstrap_reps)<=0: p.error('positive sizes required')
    if (a.output/'protocol.json').exists(): raise FileExistsError('Use a fresh output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(status='running',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  dims=sc.DIMS,methods=METHODS,regimes=REGIMES,alpha_grid=GRID.tolist(),
                  method_name='validation-calibrated minimax combination, not a Nash/game solution',
                  primary='ID score_only: trial-wise max over regime empirical CVaR90 of regret',
                  secondary='macro mean regret, quantiles, violations; utility and ETL mixture shift',
                  selector='lexicographic worst CVaR90, macro mean regret, violation, proximity to 0.5, alpha',
                  feedback='full synthetic validation counterfactuals; never test outcomes',
                  sampling='same hardware/public pool; independent train/validation/test snapshot and task RNG streams',
                  stability='node-block bootstrap, conditional on frozen validation alpha/base choice; not full-pipeline stability',
                  statistics='paired trial bootstrap CI + two-sided Wilcoxon; Holm family per split/rule',
                  superiority='require negative paired CI upper bound AND Holm p<0.05 on primary endpoint',
                  necessity='compare robust with raw, entropy, critic, mean, equal, val_single and mean_risk; endpoints allowed',
                  source_sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in
                                 ['run_research_1_claim3_game.py','core.py','scenario.py','stats.py','run_research_1.py']})
    (a.output/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    data,fits,stable,curves,diag=run(a.trials,a.nodes,a.tasks,a.bootstrap_reps,a.seed_base)
    for name,rows in [('tasks',data),('weights',fits),('stability',stable),('validation',curves),('diagnostics',diag)]:
        pd.DataFrame(rows).to_csv(a.output/f'{name}.csv',index=False)
    summary=summarize(data)
    summary.to_csv(a.output/'summary.csv',index=False)
    paired_tests(summary).to_csv(a.output/'statistics.csv',index=False)
    protocol['status']='complete'
    (a.output/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    print(a.output,flush=True)


if __name__=='__main__': main()
