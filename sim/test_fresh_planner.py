import unittest
from unittest.mock import patch

from environment import Server, User, Prep
from prediction import Prediction
from policies import Coordinated
from fresh_planner import FreshPlanner


class FreshPlannerTests(unittest.TestCase):
    def test_horizon_gate_preserves_active_prediction_and_trigger_cycle(self):
        p = FreshPlanner(fresh_window=True)
        users = [User(i, 0, 0) for i in range(4)]
        users[0].prep = Prep(1, 1, 0, 20, 1000, 1000)
        predictions = {i: Prediction(1, d, 1) for i, d in enumerate((20, 20, 5.125, 5.25))}
        with patch.object(Coordinated, 'on_step') as call:
            p.on_step(0, .25, users, {}, None, predictions, {}, None)
        passed = call.call_args.args[5]
        self.assertEqual(set(passed), {0, 2})
        self.assertEqual(len(predictions), 4)  # no mutation of shared inputs

    def test_floor_uses_observed_throughput_but_never_reduces_prediction(self):
        p = FreshPlanner(observed_floor=True)
        srv = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        p.obs_rp[1] = 250
        with patch.object(Coordinated, '_fluid_prefill', return_value=(1., .3, 7)):
            self.assertEqual(p._fluid_prefill([], [], 0, 1000, srv, True), (4., .3, 7))
        with patch.object(Coordinated, '_fluid_prefill', return_value=(6., .3, 7)):
            self.assertEqual(p._fluid_prefill([], [], 0, 1000, srv, True), (6., .3, 7))

    def test_disabled_switches_match_frozen_no_suffix(self):
        p = FreshPlanner()
        old = Coordinated(suffix_mode=False, detour=False)
        srv = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        for n in (0, 3, 6):
            args = ([n]*20, [2]*20, 0, 4000, srv, True)
            self.assertEqual(p._fluid_prefill(*args), old._fluid_prefill(*args))
        self.assertFalse(p.suffix_mode)
        self.assertEqual(p.detour_hops, 0)


if __name__ == '__main__':
    unittest.main()
