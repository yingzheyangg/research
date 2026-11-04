"""Hand-computed event timelines and common-random-number invariants."""
import copy
import unittest
import numpy as np
from . import core, scenario as sc
from .run_research_1_claim3_factorial import balanced_tasks
from .dynamic_node_selection import make_environment,simulate,service_components


def fixture():
    X=np.tile(np.array([10.,100.,100.,1e9,1e9,1000.,1000.,100.,10000.]),(2,1))
    tasks=balanced_tasks(6,77)[:2]
    for t in tasks:
        t.accel_class='cpu';t.work_cpu=100.;t.work_gpu=t.work_npu=0
        t.mem_traffic=t.io_mb=0.;t.bits_in=1e10;t.bits_out=0
        t.mem_req=t.disk_req=1.;t.deadline=100.
    env=make_environment(X,np.ones(2,bool),tasks,25,.5,rack_size=2)
    env['initial'][:]=0;env['arrivals'][:]=[0,1];env['capacity'][:]=1e9
    return env

class DynamicTests(unittest.TestCase):
    def test_nominal_decomposition_matches_physics(self):
        e=fixture();expected=sc.true_time_matrix(e['X'],e['tasks'])
        np.testing.assert_allclose(e['net']+e['local'],expected)

    def test_fcfs_analytical_wait(self):
        rows=simulate(fixture(),np.ones(core.K)/core.K,forced_nodes=[0,0])
        self.assertAlmostEqual(rows[0]['response'],20.)
        self.assertAlmostEqual(rows[1]['wait'],19.)
        self.assertAlmostEqual(rows[1]['response'],39.)

    def test_network_sharing_updates_both_active_transfers(self):
        e=fixture();e['arrivals'][:]=0
        rows=simulate(e,np.ones(core.K)/core.K,competition=True,forced_nodes=[0,1])
        for r in rows:
            self.assertAlmostEqual(r['network_elapsed'],20.)
            self.assertAlmostEqual(r['contention_delay'],10.)
            self.assertAlmostEqual(r['finish'],30.)
        self.assertAlmostEqual(simulate(e,np.ones(core.K)/core.K,forced_nodes=[0,1])[0]['finish'],20.)

    def test_common_noise_identical_trajectory_is_identical(self):
        e=fixture();w=np.ones(core.K)/core.K
        a=simulate(e,w,competition=True,noise_sigma=.2,forced_nodes=[0,1])
        b=simulate(e,w,competition=True,noise_sigma=.2,forced_nodes=[0,1])
        self.assertEqual(a,b)
        c=simulate(e,w,competition=True,noise_sigma=.2,forced_nodes=[1,1])
        self.assertEqual(a[1]['noise_multiplier'],c[1]['noise_multiplier'])

    def test_same_node_different_history_changes_time(self):
        e=fixture();w=np.ones(core.K)/core.K
        a=simulate(e,w,forced_nodes=[0,1]);b=simulate(e,w,forced_nodes=[1,1])
        self.assertEqual(a[1]['node'],b[1]['node'])
        self.assertAlmostEqual(a[1]['wait'],0)
        self.assertAlmostEqual(b[1]['wait'],19)
        self.assertNotEqual(a[1]['finish'],b[1]['finish'])

    def test_response_accounting_and_capacity(self):
        e=fixture();w=np.ones(core.K)/core.K
        for compete in (False,True):
            for sigma in (0,.15):
                rows=simulate(e,w,competition=compete,noise_sigma=sigma)
                for r in rows:
                    self.assertGreaterEqual(r['wait'],-1e-8)
                    self.assertAlmostEqual(r['response'],r['wait']+r['network_elapsed']+r['local_elapsed'])
                    self.assertTrue(e['feasible'][r['node'],r['task']])

if __name__=='__main__':unittest.main()
