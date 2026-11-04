"""Self-contained statistics toolbox for the research_1_metric paper experiment.

Pure-``numpy`` implementations of the rank, correlation, ranking-quality,
resampling and non-parametric tests the experiment needs.  scipy is deliberately
NOT a dependency (it is not installed in the project virtualenv); pandas and
matplotlib are not imported either.

Design notes
------------
* Correctness over speed.  Sample sizes are small (n <= a few thousand), so
  O(n^2) kernels (Kendall tau, Cliff's delta) are used because they are much
  easier to reason about and verify than the merge-sort variants.
* Defensive NaN/inf handling.  Paired correlation / rank statistics drop any
  index-aligned pair in which either value is non-finite, and return ``np.nan``
  when fewer than 3 usable pairs remain.
* The Wilcoxon signed-rank test uses the *exact* null distribution (dynamic
  programming over the achievable positive-rank sums, i.e. all 2^n sign
  assignments) when that is legitimate, and otherwise the tie-corrected normal
  approximation with a continuity correction.

Run ``python stats.py`` to execute the self-validation suite, which checks the
implementations against known reference values and prints PASS/FAIL per check.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = [
    "rankdata", "pearson", "spearman", "kendall_tau", "topk_overlap",
    "ndcg_at_k", "bootstrap_ci", "wilcoxon_signed_rank", "cohens_dz",
    "cliffs_delta", "holm", "paired_summary", "fmt_table",
]

# Minimum number of usable pairs for a correlation coefficient to be defined.
_MIN_PAIRS = 3

# Largest n_eff for which the exact signed-rank null distribution is built.
_EXACT_MAX_N = 22


# --------------------------------------------------------------------------- #
# internal helpers
# --------------------------------------------------------------------------- #
def _as1d(x):
    """Return `x` as a 1-D float64 array."""
    return np.asarray(x, dtype=float).ravel()


def _finite(x):
    """1-D float array with non-finite entries removed."""
    a = _as1d(x)
    return a[np.isfinite(a)]


def _clean_pair(a, b):
    """Drop index-aligned pairs in which either value is non-finite."""
    a = _as1d(a)
    b = _as1d(b)
    if a.size != b.size:
        raise ValueError("length mismatch: %d != %d" % (a.size, b.size))
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def _norm_cdf(z):
    """Standard normal lower tail P(Z <= z); erfc form is stable in both tails."""
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_sf(z):
    """Standard normal upper tail P(Z >= z)."""
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def _tie_group_sizes(v):
    """Sizes of the tie groups (multiplicity > 1) present in `v`."""
    _, counts = np.unique(v, return_counts=True)
    return counts[counts > 1].astype(np.int64)


def _coerce_rng(rng):
    """Accept None / int / seed-sequence / Generator and return a Generator."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)



# --------------------------------------------------------------------------- #
# ranks and correlations
# --------------------------------------------------------------------------- #
def rankdata(x):
    """Average ranks, ties get the mean rank (scipy.stats.rankdata 'average').

    Ranks start at 1.  A run of t tied values occupying positions p+1..p+t in
    sorted order all receive the mean rank (2p + t + 1) / 2.
    """
    a = _as1d(x)
    n = a.size
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(a, kind="stable")
    srt = a[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and srt[j] == srt[i]:  # extend the run of equal values
            j += 1
        # 0-based positions i..j-1 hold 1-based ranks i+1..j; mean = (i+1+j)/2
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def pearson(a, b):
    """Pearson r; returns np.nan if either input has zero variance."""
    a, b = _clean_pair(a, b)
    if a.size < _MIN_PAIRS:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    na = math.sqrt(float(a @ a))
    nb = math.sqrt(float(b @ b))
    if na == 0.0 or nb == 0.0:  # zero variance -> r undefined
        return np.nan
    return float((a @ b) / (na * nb))


def spearman(a, b):
    """Spearman rho = Pearson r computed on the average ranks."""
    a, b = _clean_pair(a, b)
    if a.size < _MIN_PAIRS:
        return np.nan
    return pearson(rankdata(a), rankdata(b))



def kendall_tau(a, b):
    """Kendall tau-b with tie correction (O(n^2), fine at these sizes).

    tau_b = (C - D) / sqrt((n0 - n1) * (n0 - n2)) where n0 = n(n-1)/2, n1 and n2
    are the numbers of pairs tied in `a` and in `b`.  Equivalently the two
    denominator factors are (C + D + tied-in-b-only) and (C + D + tied-in-a-only).
    """
    a, b = _clean_pair(a, b)
    n = a.size
    if n < _MIN_PAIRS:
        return np.nan
    conc = disc = 0
    tie_a_only = tie_b_only = 0
    for i in range(n - 1):
        da = a[i + 1:] - a[i]
        db = b[i + 1:] - b[i]
        s = np.sign(da) * np.sign(db)
        conc += int(np.count_nonzero(s > 0))
        disc += int(np.count_nonzero(s < 0))
        tie_a_only += int(np.count_nonzero((da == 0) & (db != 0)))
        tie_b_only += int(np.count_nonzero((db == 0) & (da != 0)))
    d1 = conc + disc + tie_b_only   # n0 - n1
    d2 = conc + disc + tie_a_only   # n0 - n2
    if d1 == 0 or d2 == 0:
        return np.nan
    return float((conc - disc) / math.sqrt(float(d1) * float(d2)))


# --------------------------------------------------------------------------- #
# ranking-quality metrics
# --------------------------------------------------------------------------- #
def topk_overlap(score_a, score_b, k):
    """|top-k(a) & top-k(b)| / k; ties broken by index, k clipped to len."""
    a, b = _clean_pair(score_a, score_b)
    n = a.size
    k = int(k)
    if n == 0 or k <= 0:
        return np.nan
    k = min(k, n)
    # stable argsort of the negated scores == descending, ties by index
    ta = set(np.argsort(-a, kind="stable")[:k].tolist())
    tb = set(np.argsort(-b, kind="stable")[:k].tolist())
    return len(ta & tb) / float(k)



def ndcg_at_k(gain, score, k):
    """NDCG@k.

    Items are ranked by `score` descending (ties by index); `gain` is used
    directly as the non-negative relevance, discounted by 1/log2(rank + 1) with
    rank starting at 1.  Normalised by the DCG of the ideal ordering of `gain`.
    Returns np.nan if the ideal DCG is 0.
    """
    g = _as1d(gain)
    s = _as1d(score)
    if g.size != s.size:
        raise ValueError("length mismatch: %d != %d" % (g.size, s.size))
    keep = np.isfinite(g) & np.isfinite(s)
    g, s = g[keep], s[keep]
    n = g.size
    k = int(k)
    if n == 0 or k <= 0:
        return np.nan
    if np.any(g < 0):
        raise ValueError("gains must be non-negative")
    k = min(k, n)
    disc = 1.0 / np.log2(np.arange(1, k + 1, dtype=float) + 1.0)
    order = np.argsort(-s, kind="stable")[:k]
    dcg = float(g[order] @ disc)
    ideal = np.sort(g)[::-1][:k]          # best achievable ordering of the gains
    idcg = float(ideal @ disc)
    if idcg == 0.0:
        return np.nan
    return dcg / idcg


# --------------------------------------------------------------------------- #
# resampling
# --------------------------------------------------------------------------- #
def bootstrap_ci(x, alpha=0.05, n_boot=10000, rng=None, stat=np.mean):
    """Percentile bootstrap CI of `stat` over the 1-D sample x.

    Returns (point, lo, hi).  `rng` may be None, an int seed or a Generator.
    """
    a = _finite(x)
    n = a.size
    if n == 0:
        return (np.nan, np.nan, np.nan)
    point = float(stat(a))
    n_boot = int(n_boot)
    if n == 1 or n_boot <= 0:           # nothing to resample
        return (point, point, point)
    gen = _coerce_rng(rng)
    idx = gen.integers(0, n, size=(n_boot, n))
    boot = np.array([float(stat(a[row])) for row in idx])
    lo, hi = np.percentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (point, float(lo), float(hi))



# --------------------------------------------------------------------------- #
# Wilcoxon signed-rank test
# --------------------------------------------------------------------------- #
def _signed_rank_counts(n):
    """Exact null distribution of W+ for n untied differences.

    Returns an int64 array `counts` of length n(n+1)/2 + 1 where counts[s] is
    the number of the 2^n sign assignments of the ranks 1..n whose positive-rank
    sum equals s.  Built by DP: including rank r shifts the distribution by r.
    """
    total = n * (n + 1) // 2
    counts = np.zeros(total + 1, dtype=np.int64)
    counts[0] = 1
    for r in range(1, n + 1):
        nxt = counts.copy()                       # rank r assigned a minus sign
        nxt[r:] += counts[:total + 1 - r]         # rank r assigned a plus sign
        counts = nxt
    return counts


def wilcoxon_signed_rank(x, y=None, alternative='two-sided'):
    """Paired Wilcoxon signed-rank test.

    `x` may be the paired differences (y=None) or the first sample, in which
    case d = x - y.  Zero differences are dropped (Wilcoxon's own convention).

    Uses the exact null distribution when n_eff <= 22 and |d| has no ties,
    otherwise the normal approximation with a continuity correction and the
    standard tie correction
        sigma^2 = n(n+1)(2n+1)/24 - sum_groups(t^3 - t)/48.

    'greater' means the median of d is > 0.  Returns
    {'stat': W, 'p': p, 'n_eff': n, 'method': 'exact'|'normal'} where W is
    min(W+, W-) for the two-sided test and W+ for the one-sided tests.
    """
    if alternative not in ('two-sided', 'less', 'greater'):
        raise ValueError("alternative must be 'two-sided', 'less' or 'greater'")
    if y is None:
        d = _finite(x)
    else:
        xa, ya = _clean_pair(x, y)
        d = xa - ya
        d = d[np.isfinite(d)]
    d = d[d != 0.0]
    n = int(d.size)
    if n == 0:
        return {'stat': 0.0, 'p': 1.0, 'n_eff': 0, 'method': 'exact'}

    absd = np.abs(d)
    ranks = rankdata(absd)
    w_plus = float(ranks[d > 0.0].sum())
    w_minus = float(ranks[d < 0.0].sum())
    ties = _tie_group_sizes(absd)

    
    if n <= _EXACT_MAX_N and ties.size == 0:
        # No ties => the ranks are exactly 1..n and W+ is an integer.
        counts = _signed_rank_counts(n)
        total = float(counts.sum())               # == 2**n
        w = int(round(w_plus))
        p_less = float(counts[:w + 1].sum()) / total     # P(W+ <= w)
        p_greater = float(counts[w:].sum()) / total      # P(W+ >= w)
        method = 'exact'
    else:
        mu = n * (n + 1) / 4.0
        var = n * (n + 1) * (2 * n + 1) / 24.0
        if ties.size:
            var -= float(np.sum(ties ** 3 - ties)) / 48.0
        if var <= 0.0:                            # degenerate; no evidence
            return {'stat': float(min(w_plus, w_minus)), 'p': 1.0,
                    'n_eff': n, 'method': 'normal'}
        sd = math.sqrt(var)
        # continuity correction: shift the observed value 0.5 toward the mean
        p_less = _norm_cdf((w_plus - mu + 0.5) / sd)
        p_greater = _norm_sf((w_plus - mu - 0.5) / sd)
        method = 'normal'

    if alternative == 'less':
        p, stat = p_less, w_plus
    elif alternative == 'greater':
        p, stat = p_greater, w_plus
    else:
        p, stat = 2.0 * min(p_less, p_greater), min(w_plus, w_minus)
    p = min(1.0, max(0.0, float(p)))
    return {'stat': float(stat), 'p': p, 'n_eff': n, 'method': method}


# --------------------------------------------------------------------------- #
# effect sizes
# --------------------------------------------------------------------------- #
def cohens_dz(d):
    """Paired effect size mean(d) / std(d, ddof=1); np.nan if std == 0."""
    a = _finite(d)
    if a.size < 2:
        return np.nan
    s = float(a.std(ddof=1))
    if s == 0.0 or not math.isfinite(s):
        return np.nan
    return float(a.mean() / s)


def cliffs_delta(a, b):
    """P(a > b) - P(a < b) over all pairs (O(n*m), fine at these sizes)."""
    x = _finite(a)
    y = _finite(b)
    if x.size == 0 or y.size == 0:
        return np.nan
    gt = lt = 0
    for v in x:
        gt += int(np.count_nonzero(y < v))
        lt += int(np.count_nonzero(y > v))
    return float(gt - lt) / float(x.size * y.size)



# --------------------------------------------------------------------------- #
# multiple-comparison correction
# --------------------------------------------------------------------------- #
def holm(pvals, labels=None):
    """Holm-Bonferroni step-down adjustment.

    Sort the m p-values ascending, multiply the i-th (0-based) by (m - i), then
    take a running maximum so the adjusted values are monotone non-decreasing
    along the sorted order, and clip to 1.0.  Results are returned in the INPUT
    order as [{'label', 'p_raw', 'p_adj', 'reject_05'}, ...].
    """
    p = _as1d(pvals)
    m = p.size
    if labels is None:
        labels = ["h%d" % i for i in range(m)]
    labels = list(labels)
    if len(labels) != m:
        raise ValueError("labels length %d != %d p-values" % (len(labels), m))
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")            # ascending
    mult = np.arange(m, 0, -1, dtype=float)         # m, m-1, ..., 1
    adj_sorted = np.maximum.accumulate(mult * p[order])
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted                         # scatter back to input order
    return [{'label': labels[i], 'p_raw': float(p[i]), 'p_adj': float(adj[i]),
             'reject_05': bool(adj[i] <= 0.05)} for i in range(m)]


# --------------------------------------------------------------------------- #
# convenience wrapper
# --------------------------------------------------------------------------- #
def paired_summary(a, b, alpha=0.05, rng=None, higher_is_better=True,
                   n_boot=10000):
    """Compare paired arrays `a` (proposed) and `b` (baseline).

    Returns mean_a, mean_b, mean_diff (a-b), the bootstrap CI on the paired
    difference, the two-sided Wilcoxon p, n_eff, Cohen's dz, Cliff's delta and
    the win rate (ties count 0.5, direction set by `higher_is_better`).
    """
    x, y = _clean_pair(a, b)
    n = x.size
    if n == 0:
        return {'mean_a': np.nan, 'mean_b': np.nan, 'mean_diff': np.nan,
                'diff_lo': np.nan, 'diff_hi': np.nan, 'p': 1.0, 'n_eff': 0,
                'dz': np.nan, 'delta': np.nan, 'win_rate': np.nan}
    d = x - y
    point, lo, hi = bootstrap_ci(d, alpha=alpha, n_boot=n_boot, rng=rng)
    wil = wilcoxon_signed_rank(d, alternative='two-sided')
    wins = np.count_nonzero(x > y) if higher_is_better else np.count_nonzero(x < y)
    draws = np.count_nonzero(x == y)
    return {'mean_a': float(x.mean()), 'mean_b': float(y.mean()),
            'mean_diff': float(point), 'diff_lo': lo, 'diff_hi': hi,
            'p': wil['p'], 'n_eff': wil['n_eff'], 'dz': cohens_dz(d),
            'delta': cliffs_delta(x, y),
            'win_rate': float(wins + 0.5 * draws) / float(n)}



# --------------------------------------------------------------------------- #
# plain-text table rendering
# --------------------------------------------------------------------------- #
def _fmt_cell(v, floatfmt):
    """Render one cell; bools before ints because bool is a subclass of int."""
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return 'True' if v else 'False'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return 'nan' if math.isnan(f) else floatfmt.format(f)
    return str(v)


def _numeric_like(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def fmt_table(rows, headers, floatfmt='{:.4f}'):
    """Render row-tuples as a fixed-width plain-text table (no external deps).

    Numeric columns are right-aligned, everything else left-aligned.
    """
    head = [str(h) for h in headers]
    ncol = len(head)
    body = [[_fmt_cell(v, floatfmt) for v in row][:ncol] for row in rows]
    body = [r + [''] * (ncol - len(r)) for r in body]

    widths = [len(h) for h in head]
    for r in body:
        for j, c in enumerate(r):
            widths[j] = max(widths[j], len(c))
    # right-align a column only if every non-empty cell in it looks numeric
    right = [all(_numeric_like(r[j]) for r in body if r[j] != '') and bool(body)
             for j in range(ncol)]

    def line(cells):
        out = []
        for j, c in enumerate(cells):
            out.append(c.rjust(widths[j]) if right[j] else c.ljust(widths[j]))
        return ' | '.join(out).rstrip()

    sep = '-+-'.join('-' * w for w in widths)
    return '\n'.join([line(head), sep] + [line(r) for r in body])


# --------------------------------------------------------------------------- #
# self-validation
# --------------------------------------------------------------------------- #
def _check(name, ok, detail=''):
    print("%-5s %-46s %s" % ('PASS' if ok else 'FAIL', name, detail))
    return bool(ok)


def _selftest():
    results = []

    # 1. monotone-but-nonlinear: Spearman is exactly 1, Pearson is not.
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = x ** 3
    rho, r = spearman(x, y), pearson(x, y)
    results.append(_check('spearman==1 & pearson<1 on monotone nonlinear',
                          abs(rho - 1.0) < 1e-12 and r < 1.0,
                          'rho=%.12f r=%.6f' % (rho, r)))

    # 2. Kendall tau-b on one adjacent swap: (9 - 1) / 10 = 0.8 exactly.
    tau = kendall_tau([1, 2, 3, 4, 5], [1, 2, 3, 5, 4])
    results.append(_check('kendall_tau one swap == 0.8', tau == 0.8,
                          'tau=%r' % tau))

    # 3. average ranks with a tie.
    rk = rankdata([10, 20, 20, 30])
    results.append(_check('rankdata([10,20,20,30])==[1,2.5,2.5,4]',
                          np.array_equal(rk, [1.0, 2.5, 2.5, 4.0]),
                          'ranks=%s' % rk.tolist()))

    # 4. exact Wilcoxon vs a brute-force enumeration of all 2^8 sign flips.
    d4 = np.array([1.5, 2.5, -0.5, 3.5, 4.5, 5.5, 6.5, -7.5])
    res4 = wilcoxon_signed_rank(d4)
    rk4 = rankdata(np.abs(d4))
    w_obs = float(rk4[d4 > 0].sum())
    # independent code path: itertools over sign patterns, no DP involved
    sums = np.array([sum(r for r, s in zip(rk4, signs) if s > 0)
                     for signs in itertools.product((1, -1), repeat=d4.size)],
                    dtype=float)
    tot = float(sums.size)
    p_bf = min(1.0, 2.0 * min(np.count_nonzero(sums <= w_obs) / tot,
                              np.count_nonzero(sums >= w_obs) / tot))
    results.append(_check('exact wilcoxon == brute-force 2^8 enumeration',
                          res4['method'] == 'exact'
                          and abs(res4['p'] - p_bf) < 1e-15
                          and sums.size == 256,
                          'p=%.10f p_bf=%.10f W=%g method=%s'
                          % (res4['p'], p_bf, res4['stat'], res4['method'])))

    # 5. ties in |d| force the normal approximation even for small n.
    res5 = wilcoxon_signed_rank([1.0, 1.0, 2.0, -3.0, 4.0, 5.0])
    results.append(_check('tied |d| falls back to normal approximation',
                          res5['method'] == 'normal',
                          'method=%s p=%.6f n_eff=%d'
                          % (res5['method'], res5['p'], res5['n_eff'])))

    # 6. Holm-Bonferroni on [0.01, 0.04, 0.03].
    #    Reference recomputed here by an explicit step-down loop (multipliers
    #    3, 2, 1 over the ascending order, then a running maximum):
    #      sorted 0.01 0.03 0.04 -> 0.03 0.06 0.04 -> cummax -> 0.03 0.06 0.06
    #    i.e. input order [0.03, 0.06, 0.06].  This matches R's
    #    p.adjust(method='holm') and statsmodels' multipletests('holm').
    pv6 = [0.01, 0.04, 0.03]
    idx6 = sorted(range(3), key=lambda i: pv6[i])
    ref6, run = [0.0] * 3, 0.0
    for pos, i in enumerate(idx6):
        run = max(run, (3 - pos) * pv6[i])
        ref6[i] = min(run, 1.0)
    got6 = [row['p_adj'] for row in holm(pv6)]
    results.append(_check('holm([0.01,0.04,0.03]) p_adj matches reference',
                          all(abs(g - e) < 1e-12 for g, e in zip(got6, ref6)),
                          'p_adj=%s ref=%s' % ([round(v, 12) for v in got6],
                                               [round(v, 12) for v in ref6])))

    # 7. NDCG@k: perfect ranking scores 1.0, reversed ranking scores less.
    gain = np.array([3.0, 2.0, 3.0, 0.0, 1.0, 2.0])
    n7 = ndcg_at_k(gain, gain, 6)
    n7r = ndcg_at_k(gain, -gain, 6)
    results.append(_check('ndcg: score==gain ->1.0, reversed -><1.0',
                          abs(n7 - 1.0) < 1e-12 and n7r < 1.0,
                          'ndcg=%.12f reversed=%.6f' % (n7, n7r)))

    # 8. percentile bootstrap CI on 500 draws of N(5,1) must bracket 5.
    samp = np.random.default_rng(0).normal(5.0, 1.0, 500)
    pt, lo, hi = bootstrap_ci(samp, rng=0)
    results.append(_check('bootstrap CI on N(5,1) brackets 5.0',
                          lo < 5.0 < hi,
                          'point=%.4f ci=(%.4f, %.4f)' % (pt, lo, hi)))

    # 9. fully separated samples -> Cliff's delta = -1.
    cd = cliffs_delta([1, 2, 3], [4, 5, 6])
    results.append(_check('cliffs_delta([1,2,3],[4,5,6]) == -1.0', cd == -1.0,
                          'delta=%r' % cd))


    n_pass = sum(results)
    print('-' * 72)
    print('%d/%d checks passed' % (n_pass, len(results)))
    return 0 if n_pass == len(results) else 1


if __name__ == '__main__':
    raise SystemExit(_selftest())

