import copy
import unittest

from environment import Server, CostParams, User, Prep
from migration_memory import MigrationMemory
from unified_resources import ResourceEngine, Job
from queue_forecast import fixed_work_forecast, QueueForecast, PreparationPlan


def server(speed=1000, parallel=1, bw=100, memory=20000):
    return Server(1,100,0,100,speed,bw,memory,parallel)


def job(uid,gpu=1000,link=0,release=0,kind='recovery',deadline=20):
    return Job(('job',uid),uid,0,1,kind,release,deadline,gpu,link,
               memory_required_mb=gpu+link)


class QueueForecastTests(unittest.TestCase):
    def test_promoted_prep_shell_is_not_double_counted(self):
        e=ResourceEngine({1:server()})
        e.add(job(0,gpu=5000,kind='prep'))
        j=Job(('move',0),0,0,1,'recovery',0,0,1000,0)
        e.add(j)
        u=User(0,0,0)  # prep already cleared by handover adapter
        q=QueueForecast(e,[u],0,.125,CostParams(),20000)
        self.assertEqual(set(q.engine.jobs),{('move',0)})
        self.assertEqual(len(e.jobs),2)  # live state remains untouched

    def test_fcfs_counterexample_and_snapshot_isolation(self):
        e=ResourceEngine({1:server(parallel=4)})
        for i in range(4): e.add(job(i,gpu=10000))
        e.advance(0,.25)
        c=job(4,release=.25,gpu=1000,deadline=2)
        e.add(c)
        before=copy.deepcopy(e.jobs)
        result=fixed_work_forecast(e,.25,.25)
        self.assertEqual(result['done'][c.key]['resource_finish'],11.)
        self.assertEqual(e.jobs,before)
        self.assertEqual(e.last_end,.25)

    def test_link_remaining_and_reallocation_match(self):
        e=ResourceEngine({1:server(bw=10)})
        e.add(job(0,gpu=0,link=1)); e.add(job(1,gpu=0,link=9))
        result=fixed_work_forecast(e,0,.25)
        self.assertAlmostEqual(result['done'][('job',0)]['resource_finish'],.2)
        self.assertAlmostEqual(result['done'][('job',1)]['resource_finish'],1.)

    def test_admission_wait_and_release_match_live_kernel(self):
        servers={1:server(memory=500,parallel=4)}
        e=ResourceEngine(servers,memory=MigrationMemory(servers,1))
        e.add(job(0,gpu=500));e.add(job(1,gpu=500))
        pred=fixed_work_forecast(e,0,.25)
        actual={}
        for step in range(4):
            _,done=e.advance(step*.25,.25)
            for j in done:
                actual[j.key]=j.finished_t
                e.memory.release(j.key)
        self.assertEqual(pred['admitted'],{('job',0):0,('job',1):.5})
        self.assertEqual({k:v['resource_finish'] for k,v in pred['done'].items()},actual)
        self.assertEqual(actual,{('job',0):.5,('job',1):1.})

    def test_existing_recovery_is_not_invisible_at_work_level(self):
        e=ResourceEngine({1:server()});e.add(job(99,gpu=10000))
        params=CostParams(kv_mb_per_token=1,decode_rate=0)
        p=PreparationPlan(0,0,1,1,1000,0,2)
        a=QueueForecast(e,[],0,.125,params,20000,'fcfs').run([p])
        b=QueueForecast(e,[],0,.125,params,20000,'work').run([p])
        self.assertEqual(a['prefix'][0],1.)
        self.assertEqual(b['prefix'][0],11.)
        self.assertGreater(b['finished'][0],a['finished'][0])

    def test_memory_level_sees_unapproved_jobs(self):
        servers={1:server(memory=1000,parallel=4)}
        e=ResourceEngine(servers,memory=MigrationMemory(servers,1))
        e.add(job(99,gpu=1000))
        params=CostParams(kv_mb_per_token=1,decode_rate=0)
        p=PreparationPlan(0,0,1,1,1000,0,2)
        a=QueueForecast(e,[],0,.125,params,20000,'work').run([p])
        b=QueueForecast(e,[],0,.125,params,20000,'memory').run([p])
        # Release/user order admits uid 0 first; use older recovery release to
        # force the known owner ahead, exactly as the real manager does.
        self.assertEqual(a['admitted'][0],0.)
        e.jobs[('job',99)].release=-1
        b=QueueForecast(e,[],0,.125,params,20000,'memory').run([p])
        self.assertEqual(b['admitted'][0],1.)
        self.assertGreater(b['prefix'][0],a['prefix'][0])

    def test_oversize_is_pending_not_free_success(self):
        servers={1:server(memory=500)}
        e=ResourceEngine(servers,memory=MigrationMemory(servers,1))
        params=CostParams(kv_mb_per_token=1,decode_rate=0)
        result=QueueForecast(e,[],0,.125,params,20000).run([
            PreparationPlan(0,0,1,1,1000,0,2)],horizon=4)
        self.assertNotIn(0,result['finished'])
        self.assertIn(0,result['pending'])

    def test_ready_prep_holds_reservation_until_handover(self):
        servers={1:server(memory=1000,parallel=4)}
        e=ResourceEngine(servers,memory=MigrationMemory(servers,1))
        params=CostParams(kv_mb_per_token=1,decode_rate=0)
        result=QueueForecast(e,[],0,.125,params,20000).run([
            PreparationPlan(0,0,1,1,1000,0,3),
            PreparationPlan(1,0,1,1,1000,0,5)])
        self.assertEqual(result['admitted'][1],3.125)
        self.assertEqual(result['prefix'][1],4.125)


if __name__ == '__main__': unittest.main()
