"""Default routing and behavior preservation under changing predictions."""
import unittest
from unittest.mock import patch

import external_policy_pilot as pilot
import burst_experiment as burst
import external_baseline_validation as smoke
from admission_cost_probe import semantic_digest
from optimized_coordinated import OptimizedQueueCoordinated
from compact_forecast import SharedGrowthFull
from recovery_coordinated import QueueSplitFull, RecoveryFull
from fast_qmac import FastRecoveryFull
from queue_coordinated import QueueCoordinated


def task(seed=9601):
    return dict(stage='full-default-unit',cohort=4,spread=1.,background=2,
                slots=8,seed=seed,policy='full',dt=.125,episodes=1,seconds=60)


class DefaultOptimizationTests(unittest.TestCase):
    def test_main_and_burst_full_route_to_adopted_recovery(self):
        t=task()
        for policy in (pilot.make_policy('full',pilot.config(t)),
                       burst.make_policy('queue-memory')):
            self.assertIs(type(policy),FastRecoveryFull)
            self.assertTrue(hasattr(policy,'prepare_resources'))
            self.assertEqual(policy.name,'queue-memory-v1')
        # Historical external smoke driver remains pinned for reproduction.
        self.assertIs(type(smoke.make_policy('full')),OptimizedQueueCoordinated)
        # Preserve historic diagnostic levels, not silently upgrade the ablation.
        self.assertIs(type(burst.make_policy('queue-fcfs')),QueueCoordinated)
        self.assertIs(type(burst.make_policy('queue-work')),QueueCoordinated)

    def test_default_equals_reference_with_prediction_changes(self):
        scenario=pilot.base.scenario
        for mode in ('dropout','deadline','target'):
            def changed(t,cfg):
                servers,trace,meta=scenario(t,cfg)
                for i,(_,preds) in enumerate(trace):
                    for uid,p in list(preds.items()):
                        if mode=='dropout' and i%5==0:preds.pop(uid)
                        elif mode=='deadline' and i%4<2:p.t_ho+=.5
                        elif mode=='target' and i%6==0:p.target=0
                return servers,trace,meta
            t=task();records=[]
            with patch.object(pilot.base,'scenario',changed):
                with patch.object(pilot,'make_policy',lambda *args:QueueSplitFull()):
                    records.append(pilot.run_task(t))
                records.append(pilot.run_task(t))  # actual default factory
            for r in records:
                pilot.validate([pilot.seal(r,'unit')],[t],'unit')
                self.assertTrue(pilot.gate(r))
            self.assertEqual(semantic_digest(records[0]),semantic_digest(records[1]),mode)


if __name__=='__main__':unittest.main()
