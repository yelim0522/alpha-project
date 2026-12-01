import unittest

import burst_experiment as exp


class BurstTests(unittest.TestCase):
    def test_matrix_and_exact_burst_range(self):
        self.assertEqual(len(exp.tasks()),78)
        t=exp.tasks()[0];cfg=exp.config(t)
        _,trace,episodes=exp.scenario(t,cfg)
        for ep in episodes:
            self.assertEqual(max(ep['arrivals'][:8])-min(ep['arrivals'][:8]),1.)
        self.assertEqual(len(trace),1440)
        self.assertEqual(cfg.vram_mb,8*4096*cfg.kv_mb_per_token)

    def test_same_workload_spread_only_changes_arrivals(self):
        t=exp.tasks()[0];b=dict(t,spread=8.)
        _,_,a=exp.scenario(t,exp.config(t));_,_,b=exp.scenario(b,exp.config(b))
        self.assertEqual([x['tokens'] for x in a],[x['tokens'] for x in b])
        for ep in b:self.assertEqual(max(ep['arrivals'][:8])-min(ep['arrivals'][:8]),8.)

    def test_small_end_to_end_all_levels(self):
        rows=[]
        for key in ('early','queue-fcfs','queue-work','queue-memory'):
            t=dict(exp.tasks()[0],policy=key,seconds=35,episodes=1)
            r=exp.run_task(t);r['manifest_sha256']='test';rows.append(r)
            exp.validate([r],[t],'test')
            self.assertEqual(r['cohort']['completed'],8)
        self.assertEqual(len({r['trace_sha256'] for r in rows}),1)


if __name__=='__main__':unittest.main()
