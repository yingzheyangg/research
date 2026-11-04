import unittest
from dataclasses import asdict
import numpy as np
from . import core, scenario as sc
from .run_research_1 import Trial, ENG_BOUNDS
from .run_research_1_claim3_factorial import balanced_tasks, geometry, components, REGIMES

class FactorialTests(unittest.TestCase):
    def test_task_balance_reproducibility_and_variation(self):
        a=balanced_tasks(60,17);b=balanced_tasks(60,17);c=balanced_tasks(60,18)
        self.assertEqual([asdict(t) for t in a],[asdict(t) for t in b])
        self.assertNotEqual(a[0].work_cpu,c[0].work_cpu)
        for part in (a[30:40],a[40:50]):
            self.assertGreater(np.std([t.io_mb for t in part]),0)
        self.assertEqual([t.tid for t in a],list(range(60)))
        with self.assertRaises(ValueError):balanced_tasks(61,17)

    def test_factorial_preserves_archetypes_and_visibility(self):
        env=[Trial(100,M=40,j_eval=1,j_task=1,j_cal=1,**cfg) for cfg in REGIMES.values()]
        for e in env[1:]:
            np.testing.assert_array_equal(e.meta['archetype'],env[0].meta['archetype'])
            np.testing.assert_array_equal(e.pub,env[0].pub)

    def test_geometry_and_time_reconstruction(self):
        tr=Trial(101,M=40,j_eval=1,j_task=12,j_cal=1)
        Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS)
        we=core.entropy_weights(Z,np.ones(core.K,bool));wc=core.critic_weights(Z,np.ones(core.K,bool))
        diag=geometry(we,wc);alpha,w=core.game_combine([we,wc])
        self.assertAlmostEqual(diag['alpha_E'],alpha[0])
        for t in tr.tasks:
            for x in tr.snap_te[0]:
                truth=sc.true_time(x,t)
                if np.isfinite(truth):self.assertAlmostEqual(components(x,t)['reconstructed_time'],truth,places=8)

if __name__=='__main__':unittest.main()
