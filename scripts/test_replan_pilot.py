import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import replan_pilot as pilot
from environment import User, Prep, Server, CostParams, LinkLoad, edf_key
from metrics import Metrics
from policies import Coordinated
from prediction import Prediction


class ReplanTests(unittest.TestCase):
    def setup_case(self, key="replan-full"):
        p = pilot.make_policy(key)
        p.reset()
        u = User(0, 0, 0, tokens=1000, server=0, anchor=0)
        u.session = 1
        p.plans[0] = dict(target=1, t_ho=5, start=0, tw=5, dur=1, stream=True)
        p.memory = SimpleNamespace(deferred={(0, 1, 1, False)})
        return p, u

    def step_probe(self, p, u, predictions=None):
        with patch.object(Coordinated, "on_step") as parent:
            p.on_step(1, .5, [u], {}, None,
                      predictions if predictions is not None else {0: Prediction(1, 5, 1)}, {}, None)
            parent.assert_called_once()

    def test_only_rejected_unstarted_plan_is_invalidated(self):
        p, u = self.setup_case()
        self.step_probe(p, u)
        self.assertNotIn(0, p.plans)
        self.assertEqual(p.replan_count, 1)
        self.assertEqual(p.memory.deferred, {(0, 1, 1, False)})

    def test_no_deferral_or_stale_session_does_not_invalidate(self):
        for rejected in (set(), {(0, 0, 1, False)}, {(0, 1, 2, False)}, {(0, 1, 1, True)}):
            p, u = self.setup_case()
            p.memory.deferred = rejected
            self.step_probe(p, u)
            self.assertIn(0, p.plans)
            self.assertEqual(p.replan_count, 0)

    def test_active_prep_and_lost_prediction_are_not_replanned(self):
        p, u = self.setup_case()
        u.prep = Prep(1, 1, 0, 5, 1000, 1000)
        self.step_probe(p, u)
        self.assertEqual(p.replan_count, 0)
        p, u = self.setup_case()
        self.step_probe(p, u, {})
        self.assertEqual(p.replan_count, 0)

    def test_real_planner_replaces_stale_plan_without_mutating_reservation(self):
        p, u = self.setup_case()
        # A real memory fixture only queues requests. No resource progression.
        queued = []
        p.memory.request = lambda *args, **kwargs: queued.append((args, kwargs))
        server = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        p.on_step(1, .5, [u], {1: server}, CostParams(kv_mb_per_token=1, decode_rate=10),
                  {0: Prediction(1, 5, 1)}, {1: LinkLoad()}, Metrics())
        self.assertEqual(p.replan_count, 1)
        self.assertGreater(p.plans[0]["start"], 0)
        self.assertEqual(p.replan_later, 1)
        self.assertIsNone(u.prep)
        p.reset()
        self.assertEqual(p.replan_count, 0)

    def test_factor_pairs_keep_other_settings_identical(self):
        for a, b in (("replan-full", "full"), ("replan-stream", "no-suffix")):
            x, y = pilot.policy_spec(a), pilot.policy_spec(b)
            for d in (x, y):
                for k in ("key", "name", "replan_after_deferral"):
                    d.pop(k)
            self.assertEqual(x, y)
        for key in pilot.KEYS:
            p = pilot.make_policy(key)
            self.assertIs(p.order_key, edf_key)
            self.assertEqual(p.recovery_counting, "all-recovery-v2")

    def test_dry_run_and_counter_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "absent"
            with patch.object(pilot.experiment, "execute", side_effect=AssertionError("simulation")):
                pilot.main(["--output-dir", str(path)])
            self.assertFalse(path.exists())
        p, _ = self.setup_case()
        result = pilot.instrument(lambda *a, **kw: {"sit_mean_s": 1})(p)
        self.assertEqual(result["sit_mean_s"], 1)
        self.assertEqual(result["replan_count"], 0)


if __name__ == "__main__":
    unittest.main()
