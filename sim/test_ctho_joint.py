import math
import unittest

from ctho_joint import (Request, Model, checked, optimize, replay, paper_transfer_bound,
                        causal_transfer_finish, split_work, batch_finish, audit_replay)


class CtHOTests(unittest.TestCase):
    def test_single_user_analytic_balance(self):
        for mode in ('paper-v1','causal-reference'):
            plan = optimize([Request(0,0,6)], Model(1,.5,0,1), mode)
            self.assertAlmostEqual(plan['prefix_tokens'], 4)
            self.assertAlmostEqual(plan['executed_worst_s'], 2)

    def test_simultaneous_arrivals_paper_matches_execution(self):
        rs = [Request(0,0,2), Request(1,0,4)]
        plan = optimize(rs, Model(1,.5,0,1))
        self.assertAlmostEqual(plan['prefix_tokens'], 8/3)
        self.assertAlmostEqual(plan['predicted_worst_s'], plan['executed_worst_s'])

    def test_eq18_idle_gap_counterexample_is_preserved(self):
        rs, m = [Request(0,0,1), Request(1,10,100)], Model(1,.1,0,1)
        self.assertEqual(paper_transfer_bound(rs,m,0), 91)
        actual = replay(rs,m,0)
        self.assertEqual(actual['transfer_worst_s'], 100)
        self.assertEqual(actual['transfer_finish_s'], {0:1,1:110})
        self.assertEqual(actual['ledger'][1]['start_s'], 10)

    def test_paper_and_causal_optimizer_are_not_conflated(self):
        rs, m = [Request(0,0,1), Request(1,10,100)], Model(1,.1,0,1)
        paper = optimize(rs,m,'paper-v1')
        causal = optimize(rs,m,'causal-reference')
        self.assertAlmostEqual(paper['prefix_tokens'], 800/11)
        self.assertAlmostEqual(paper['predicted_worst_s'], 190/11)
        self.assertAlmostEqual(paper['executed_worst_s'], 300/11)
        self.assertAlmostEqual(causal['prefix_tokens'], 900/11)
        self.assertAlmostEqual(causal['executed_worst_s'], 200/11)
        self.assertFalse(paper['production_ready'])

    def test_same_arrival_tie_is_deterministic_by_id(self):
        rs = [Request(3,0,1), Request(1,0,2)]
        actual = replay(rs, Model(1,0,0,1),0)
        self.assertEqual([e['uid'] for e in actual['ledger']], [1,3])

    def test_zero_transfer_does_not_delay_the_link(self):
        rs, m = [Request(0,0,10), Request(1,20,2)], Model(1,.1,0,1)
        self.assertEqual(causal_transfer_finish(rs,m,5), {0:5,1:20})
        actual = replay(rs,m,5)
        self.assertEqual(actual['transfer_finish_s'], {0:5,1:20})
        self.assertEqual(len(actual['ledger']), 1)

    def test_literal_zero_prefix_batch_barrier_is_explicit(self):
        rs, m = [Request(0,0,1), Request(1,10,1)], Model(10,.1,.2,1)
        self.assertAlmostEqual(replay(rs,m,0)['finish_s'][0], 10.2)

    def test_split_conserves_each_context_and_counts_padding_separately(self):
        rs = [Request(0,0,2), Request(1,0,6)]
        work = split_work(rs,4)
        self.assertEqual(work, {0:(2,0),1:(4,2)})
        for r in rs: self.assertEqual(sum(work[r.uid]),r.context_tokens)

    def test_grid_and_continuous_search(self):
        rs, m = [Request(0,0,2), Request(1,0,4)], Model(1,.5,0,1)
        grid = optimize(rs,m,'causal-reference',integer_grid=True)
        self.assertEqual(grid['prefix_tokens'], 3)
        self.assertLess(optimize(rs,m,'causal-reference')['executed_worst_s'],grid['executed_worst_s'])

    def test_cycle_boundary_never_starts_before_last_arrival(self):
        rs = [Request(0,.3,3)]
        self.assertAlmostEqual(batch_finish(rs,Model(1,0,0,.1),0),.3)
        rs = [Request(0,.300001,3)]
        self.assertAlmostEqual(batch_finish(rs,Model(1,0,0,.1),0),.4)

    def test_invalid_input_is_rejected(self):
        m = Model(1,.1,0,1)
        for rs in ([],[Request(0,-1,2)],[Request(0,0,0)],
                   [Request(0,0,2),Request(0,1,2)],[Request(0,math.nan,2)]):
            with self.assertRaises(ValueError): checked(rs,m)
        for bad in (Model(0,.1,0,1),Model(1,-1,0,1),Model(1,.1,0,0)):
            with self.assertRaises(ValueError): optimize([Request(0,0,2)],bad)
        with self.assertRaises(ValueError): optimize([Request(0,0,2)],m,'unknown')
        with self.assertRaises(ValueError): replay([Request(0,0,2)],m,3)

    def test_ledger_validator_detects_early_or_excess_service(self):
        rs,m = [Request(0,1,2)],Model(1,0,0,1)
        with self.assertRaises(AssertionError):
            audit_replay(rs,m,0,[dict(uid=0,start_s=0,end_s=2,tokens=2)],{0:2})
        with self.assertRaises(AssertionError):
            audit_replay(rs,m,0,[dict(uid=0,start_s=1,end_s=2,tokens=2)],{0:2})


if __name__ == '__main__': unittest.main()
