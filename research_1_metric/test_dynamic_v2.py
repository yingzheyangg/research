import unittest
import numpy as np
from .dynamic_node_selection_v2 import Engine,environment,residual_mean,replay
from .test_dynamic_node_selection import fixture
from .dynamic_node_selection import base_utilities
from . import core


def env():
    e=fixture();e['initial_mean']=5.;e['noise_local']=e['noise'].copy();return e

class DynamicV2Tests(unittest.TestCase):
    def test_residual_positive_after_nominal_elapsed(self):
        self.assertGreater(residual_mean(10,12,.15),0)
        self.assertEqual(residual_mean(10,12,0),0)
        self.assertEqual(residual_mean(10,0,.15),10)
        self.assertAlmostEqual(residual_mean(10,4,0),6)

    def test_conditional_residual_matches_independent_samples(self):
        sigma=.3
        sample=10*np.exp(sigma*np.random.default_rng(17).standard_normal(500000)-.5*sigma**2)
        for consumed in (5.,10.,15.):
            empirical=(sample[sample>consumed]-consumed).mean()
            self.assertLess(abs(residual_mean(10,consumed,sigma)-empirical),.03)

    def test_fcfs_and_shared_network(self):
        e=env();x=Engine(e,False,0)
        for j,i in enumerate([0,0]):
            arrival=e['arrivals'][j]
            while x.now<arrival:x.advance(arrival)
            b,o=x.estimates(j);x.admit(j,i,b,o)
        x.drain_until();self.assertAlmostEqual(x.rows[1]['response'],39)
        e=env();e['arrivals'][:]=0;x=Engine(e,True,0)
        for j,i in enumerate([0,1]):
            b,o=x.estimates(j);x.admit(j,i,b,o)
        x.drain_until()
        self.assertAlmostEqual(x.rows[0]['finish'],30)
        self.assertAlmostEqual(x.rows[1]['network_elapsed'],20)

    def test_estimator_cannot_access_future_service_realization(self):
        e=env();x=Engine(e,True,.15)
        b,o=x.estimates(0);x.admit(0,0,b,o);x.advance(1)
        expected=x.estimates(1)
        clone=x.clone();clone.remaining*=10;clone.noise_net=clone.noise_net*7;clone.noise_local=clone.noise_local*8
        actual=clone.estimates(1)
        np.testing.assert_allclose(expected[0],actual[0]);np.testing.assert_allclose(expected[1],actual[1])

    def test_replay_checkpoint_and_same_choice_equality(self):
        e=env();x=Engine(e,True,.15);w=np.ones(core.K)/core.K
        U=base_utilities(e,w);before=x.snapshot_id()
        rr=replay(x,0,['method_a','method_b','eft'],{'method_a':U,'method_b':U})
        self.assertEqual(before,x.snapshot_id());self.assertEqual(rr[0]['node'],rr[1]['node'])
        self.assertEqual(rr[0]['finish'],rr[1]['finish'])
        self.assertEqual(len(set(r['checkpoint'] for r in rr)),1)

    def test_eft_is_estimated_backlog_plus_own(self):
        e=env();x=Engine(e,True,.15);b,o=x.estimates(0)
        i,bb,oo=x.choose(0,'eft')
        self.assertEqual(i,int(np.argmin(b+o)))
        j,_,_=x.choose(0,'least_backlog');self.assertEqual(j,int(np.lexsort((np.arange(2),o,b))[0]))

    def test_closed_accounting_busy_window(self):
        e=env();x=Engine(e,True,.15);w=np.ones(core.K)/core.K
        rows,metrics=x.run('game_raw',base_utilities(e,w))
        for r in rows:
            self.assertAlmostEqual(r['response'],r['wait']+r['network_elapsed']+r['local_elapsed'])
        self.assertGreaterEqual(metrics['node_busy_fraction'],0);self.assertLessEqual(metrics['node_busy_fraction'],1)
        self.assertEqual(metrics['busy_zero_estimate'],0)

if __name__=='__main__':unittest.main()
