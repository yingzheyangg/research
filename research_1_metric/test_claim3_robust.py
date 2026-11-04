"""Focused regression checks for risk estimation, isolation and paired endpoints."""
import unittest
import numpy as np
import pandas as pd
from . import core, scenario as sc
from .run_research_1 import Trial, ENG_BOUNDS
from .run_research_1_claim3_game import cvar, choose, prepare, evaluate, paired_tests, METHODS

class RobustProtocolTests(unittest.TestCase):
    def test_cvar_fractional_boundary_and_ties(self):
        self.assertAlmostEqual(cvar([0,1,2,3],.625), 8/3)
        self.assertAlmostEqual(cvar([0]*99+[100]),10)
        self.assertAlmostEqual(cvar([1]*100),1)
        self.assertAlmostEqual(cvar([0,0,4,8],0),3)

    def test_objective_precedence(self):
        curve=[dict(alpha=a,worst_cvar90=c,mean_regret=m,violation=0)
               for a,c,m in [(0,4,1),(.5,3,2),(1,3,3)]]
        self.assertEqual(choose(curve,'worst_cvar90'),.5)
        self.assertEqual(choose(curve,'mean_regret'),0)

    def test_shared_evaluator_matches_core_and_records_empty_tasks(self):
        tr=Trial(14,M=50,n_te=1,j_task=10,j_eval=1,j_cal=1)
        pipe=core.Pipeline(given_bounds=ENG_BOUNDS).fit(tr.X_tr,tr.pub_tr)
        X=tr.snap_te[0]; out=pipe.score(X,tr.pub)
        for rule in ('score_only','utility'):
            rows=evaluate(pipe.w,prepare(X,tr.pub,tr.tasks),rule,ranking=True)
            for row,task in zip(rows,tr.tasks):
                chosen,_,_=core.select_node(out,X,tr.pub,task,rule=rule)
                self.assertEqual(row['selected_node'],chosen)
                if chosen>=0:
                    self.assertTrue(tr.pub[chosen]);self.assertGreaterEqual(row['regret'],-1e-12)
        rows=evaluate(pipe.w,prepare(X,np.zeros(50,bool),tr.tasks))
        self.assertEqual(len(rows),len(tr.tasks))
        self.assertTrue(all(r['valid']==0 for r in rows))

    def test_paired_tests_use_correct_metrics_and_trial_units(self):
        records=[]
        for t in range(3):
            for regime in ('a','b'):
                for i,m in enumerate(METHODS):
                    records.append(dict(trial=t,regime=regime,split='id',rule='score_only',method=m,
                                        mean_regret=i+t,cvar90=2*i+t,p90=3*i+t,p99=4*i+t,
                                        violation=.01*i,ndcg5=.02*i))
        r=paired_tests(pd.DataFrame(records))
        v=r[(r.target=='game_robust')&(r.baseline=='entropy')]
        self.assertAlmostEqual(v[v.metric=='violation'].iloc[0].mean_a,.05)
        self.assertAlmostEqual(v[v.metric=='ndcg5'].iloc[0].mean_a,.1)
        self.assertTrue((v.n_trials==3).all())
        self.assertTrue((r.p_holm>=r.p-1e-12).all())

if __name__=='__main__':unittest.main()
