# Research 2 pilot experiment

Generated with fixed training/evaluation seeds in 113.3 s.

Configuration: M=10, H=48, visibility=0.45, probe budget=12, alpha=0.80, PPO updates=30, batch=8, evaluation seeds=20.

| Method | J0 | Violation | Episode CVaR | Probes | Misadmission | Reject | Censoring |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle-full | 0.838 | 0.002 | 0.007 | 0.00 | 0.002 | 0.104 | 0.043 |
| Congestion-greedy | 1.394 | 0.325 | 76.410 | 0.00 | 0.697 | 0.000 | 0.693 |
| Bayes-filter+VOI | 1.838 | 0.147 | 57.483 | 12.00 | 0.232 | 0.173 | 0.230 |
| FF-PPO | 1.233 | 0.112 | 55.742 | 0.00 | 0.211 | 0.113 | 0.252 |
| Proposed-GRU-CVaR | 2.959 | 0.102 | 46.239 | 12.00 | 0.184 | 0.330 | 0.144 |
| No-probe | 3.071 | 0.110 | 49.394 | 0.00 | 0.209 | 0.351 | 0.153 |
| Random-probe | 2.880 | 0.088 | 38.694 | 12.00 | 0.168 | 0.325 | 0.133 |
| No-chance-admission | 1.813 | 0.362 | 88.521 | 12.00 | 0.867 | 0.000 | 0.854 |
| Symmetric-match | 2.788 | 0.083 | 46.867 | 12.00 | 0.148 | 0.314 | 0.122 |
| Shuffled-confidence | 2.934 | 0.095 | 57.300 | 12.00 | 0.171 | 0.329 | 0.153 |

## Visibility falsification check

Ordered non-increasing Delta(v): True.
Complete-visibility paired TOST (margin=0.10): p=0.001988, equivalent=True.

## Falsification outcome

Chance admission is supported: removing it sharply increases misadmission, violation rate, and tail risk. Active probing improves J0 and CVaR over no-probe, and its J0 advantage decreases monotonically as visibility rises. However, random probing outperforms the current VOI-candidate policy, symmetric matching has lower mean J0/violation than asymmetric matching, and confidence shuffling gives mixed results. Those mechanisms are not empirically established by this run.

This is a synthetic mechanism experiment, not a production-trace claim. Confidence intervals in research_2_summary.csv are episode-block bootstrap intervals.
