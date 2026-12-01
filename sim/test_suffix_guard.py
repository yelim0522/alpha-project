import random
import unittest
from unittest.mock import patch

from environment import CostParams, Server
from policies import Coordinated
from suffix_guard import CostGuardedCoordinated, defer_improves_interruption


class SuffixGuardTests(unittest.TestCase):
    def test_prefix_dominated_and_equal_costs_keep_streaming(self):
        self.assertFalse(defer_improves_interruption(5, 3, 1))
        self.assertFalse(defer_improves_interruption(0, 1, 1))
        self.assertFalse(defer_improves_interruption(0, 0, 1))
        self.assertTrue(defer_improves_interruption(0, 4, 1))

    def test_utilization_threshold_cannot_force_worse_recovery(self):
        srv = Server(0, 0, 0, 1, 1970, 37.5, 6000, 4)
        params = CostParams()
        old, new = Coordinated(detour=False), CostGuardedCoordinated()
        # Seven streams exceed the old 60% threshold but each still has enough
        # modeled bandwidth to deliver its suffix before handover.
        with patch.object(old, '_fluid_prefill', return_value=(1., 0., 7)), \
             patch.object(new, '_fluid_prefill', return_value=(1., 0., 7)):
            a = old._cost_k(3, 3, 1970, srv, ([], []), 0, params, True)
            b = new._cost_k(3, 3, 1970, srv, ([], []), 0, params, True)
        self.assertFalse(a[1])
        self.assertTrue(b[1])
        self.assertLess(b[0], a[0])
        self.assertEqual(a[2], b[2])

    def test_really_slow_link_can_still_select_deferral(self):
        srv = Server(0, 0, 0, 1, 1970, 1, 6000, 4)
        policy = CostGuardedCoordinated()
        with patch.object(policy, '_fluid_prefill', return_value=(1., 0., 7)):
            _, stream, _ = policy._cost_k(3, 3, 1970, srv, ([], []), 0, CostParams(), True)
        self.assertFalse(stream)

    def test_other_cost_terms_match_frozen_baseline(self):
        rng = random.Random(42)
        for contended, suffix_mode in ((False, True), (True, False)):
            old = Coordinated(detour=False, suffix_mode=suffix_mode)
            new = CostGuardedCoordinated(suffix_mode=suffix_mode)
            srv = Server(0, 0, 0, 1, 1970, 37.5, 6000, 4)
            for _ in range(30):
                K, tw = rng.uniform(500, 8000), rng.uniform(.2, 5)
                occ = ([rng.randrange(6) for _ in range(40)], [rng.randrange(6) for _ in range(40)])
                args = (tw, 5, K, srv, occ, 0, CostParams(), contended)
                self.assertEqual(old._cost_k(*args), new._cost_k(*args))


if __name__ == '__main__':
    unittest.main()
