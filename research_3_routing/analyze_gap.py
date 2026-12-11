"""Paired gaps between methods on development seeds (exploratory)."""
import sys

import numpy as np
import pandas as pd

METRICS = ["ratio_p95", "viol", "inter_sat90"]
OTHERS = ("shortest", "ecmp", "widest", "prior-only", "zero-fill", "belief-mean", "robust")


def boot(x, n=2000, seed=20261130):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def main(path, ref="oracle", sweeps=None, others=OTHERS):
    d = pd.read_csv(path)
    for sw in sweeps or d.sweep.unique():
        for v in sorted(d[d.sweep == sw].value.unique(), key=str):
            s = d[(d.sweep == sw) & (d.value == v)]
            piv = {k: s.pivot(index="seed", columns="method", values=k) for k in METRICS}
            print(f"[{sw}={v}] n_seeds={piv['viol'].shape[0]}")
            for o in others:
                if o not in piv["viol"]:
                    continue
                cells = []
                for k in METRICS:
                    mean, lo, hi = boot(piv[k][o] - piv[k][ref])
                    cells.append(f"{k} {mean:+.3f}[{lo:+.3f},{hi:+.3f}]")
                print(f"  {o:12s}: " + "  ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1], sweeps=sys.argv[2:] or None)
