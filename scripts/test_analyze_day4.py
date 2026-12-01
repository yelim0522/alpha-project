"""Synthetic event matching tests; no simulation."""
import copy
import unittest

from analyze_day4 import admitted_at, event_map, pair_events


def fixture(prepared, sits):
    events = [dict(t=2.0, user=i, session=1, target=1, mode="migrate", used_prep=p,
                   sit_s=s, recompute_tokens=10, transfer_mb=1)
              for i, (p, s) in enumerate(zip(prepared, sits))]
    memory = [dict(event="admit", owner=[i, 1, 1, 1], actual_t=1.0)
              for i, p in enumerate(prepared) if p]
    return dict(task=dict(config=dict(seed=0, dt=.5)), metrics=dict(sit_mean_s=sum(sits)/len(sits)),
                audit=dict(handovers=events, sit_events_s=sits, memory_events=memory))


class AnalysisTests(unittest.TestCase):
    def test_four_group_decomposition_and_immediate_defer(self):
        early = fixture([False, False, True, True], [2, 2, 1, 1])
        full = fixture([False, True, False, True], [2, 1, 3, .5])
        full["audit"]["memory_events"].append(dict(event="defer", t=1.5, user=2, session=1, target=1))
        rows = pair_events(early, full, "fixture")
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(sum(r["contribution_to_mean_s"] for r in rows), .125)
        missed = next(r for r in rows if r["early_prepared"] and not r["full_prepared"])
        self.assertEqual(missed["full_previous_step_defer_count"], 1)

    def test_duplicate_or_unmatched_events_rejected(self):
        a = fixture([True, False], [1, 2])
        bad = copy.deepcopy(a)
        bad["audit"]["handovers"][1] = bad["audit"]["handovers"][0]
        with self.assertRaises(ValueError):
            event_map(bad)
        bad = copy.deepcopy(a)
        bad["audit"]["handovers"][1]["t"] = 3
        with self.assertRaises(ValueError):
            pair_events(a, bad, "fixture")

    def test_same_cycle_admission_cannot_supply_earlier_handover(self):
        event = dict(t=2, user=0, session=1, target=1)
        self.assertEqual(admitted_at({(0, 1, 1): [1, 2]}, event), 1)
        with self.assertRaises(ValueError):
            admitted_at({(0, 1, 1): [2]}, event)


if __name__ == "__main__":
    unittest.main()
