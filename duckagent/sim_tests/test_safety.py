"""Real simulation, cancellation races and tamper tests. No external calls."""
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch
import json
import tempfile
import threading
import unittest
import numpy as np

from duckagent.core.dispatch import Port, Revoked
from duckagent.core.telemetry import audit_receipt, check_stop
from duckagent.mission_r19 import parse
from duckagent.runtime_r17 import Mailbox, Cloud
from duckagent.sim_r17 import Engine


class SafetyTests(unittest.TestCase):
    def test_port_denies_wrong_target_and_revocation_race(self):
        mail = Mailbox()
        seq = mail.submit("去绿球")
        session = SimpleNamespace(world=SimpleNamespace(tick=0),closed=False,act=Mock())
        def stop(*args,**kw):
            worker=threading.Thread(target=mail.cancel)
            worker.start()
            worker.join(2)
            self.assertFalse(worker.is_alive())
        port = Port(session,lambda:not mail.current(seq),goals=parse("去绿球"),
                    version=seq,arm="memory",log=None,notify=stop)
        port.authority.observe(0,["red","green"])
        args = dict(version=seq,goal=1,number=1)
        for bad in (dict(skill="approach",target="red"),dict(skill="wait",seconds=1),
                    dict(skill="find",target="red")):
            with self.assertRaises(PermissionError):
                port.act(bad,1,**args)
        with self.assertRaises(Revoked):
            port.act(dict(skill="approach",target="green"),1,**args)
        session.act.assert_not_called()

    def test_stop_uses_intervals_and_whole_tail(self):
        states = np.zeros((60,46))
        v = np.zeros((60,3))
        self.assertEqual(check_stop(states,v,10,60),(True,False,.98))
        self.assertEqual(check_stop(states,v,9,60),(True,True,1.))
        rec = dict(safe=True,stopped=True,settled=True,dwell=1.,tick=60,tail_start=9)
        for i,value in ((0,.03),(2,-.10)):
            v[9,i]=value
            with self.assertRaises(ValueError):
                audit_receipt(states,v,rec)
            v.fill(0)
        states[10,-2]=.01
        with self.assertRaises(ValueError):
            audit_receipt(states,v,rec)
        states.fill(0)
        with self.assertRaises(ValueError):
            audit_receipt(states,v,dict(rec,dwell=.88))

    def test_cancel_moving_does_not_dispatch_next(self):
        mail=Mailbox()
        events=[]
        class Trial(Engine):
            sent=False
            def pace(self,*args):
                if self.w.tick>=50 and not self.sent and self.w.last_command[0]>0:
                    self.sent=True
                    t=threading.Thread(target=mail.submit,args=("去绿球，找不到就改去红球，取消任务",))
                    t.start()
                    t.join(2)
        def emit(e):
            events.append(e)
            if e["status"]=="ready":
                mail.submit("去绿球，去红球")
            elif e["status"] in ("done","stopped","failed","choice"):
                mail.cancel(True)
        engine=Trial(mail,emit,speed=0,cloud=Cloud(limit=0))
        engine.serve()
        self.assertEqual([e["target"] for e in events if e["status"]=="skill"],["green"])
        rec,=[e for e in events if e["status"]=="receipt"]
        self.assertEqual(rec["reason"],"cancelled")
        self.assertTrue(rec["safe"] and rec["settled"] and rec["zero"])
        self.assertEqual(check_stop(engine.w.trace,engine.velocity.array(),rec["tail_start"],rec["tick"])[:2],
                         (True,True))
        self.assertFalse(np.asarray(engine.w.trace)[rec["tail_start"]:,-2:].any())

    def test_clarification_is_bounded(self):
        mail = Mailbox()
        engine = Engine(mail,lambda e:None,speed=0,cloud=Cloud(limit=0))
        engine.w = SimpleNamespace(tick=0)
        engine.velocity = None
        engine.robot = SimpleNamespace(remaining=lambda:60)
        engine.observe = lambda:["green"]
        def submit(text,mode="offline"):
            mail.submit(text,mode,"dummy")
            engine.execute(mail.take())
        with patch("duckagent.sim_r17.execute_mission",return_value=(
                dict(reason="done",memory={},visits=["red"]),[],None)) as execute:
            question="去那颗球，找不到改去另一个"
            submit(question)
            execute.assert_not_called()
            submit("红球")
            self.assertEqual(execute.call_args.args[1][0].alternative,"green")
            submit(question)
            submit("改去红球")
            self.assertFalse(execute.call_args.args[1][0].alternative)
            submit(question)
            submit("红球","hybrid")
            self.assertFalse(execute.call_args.args[1][0].alternative)
            submit(question)
            mail.submit("去绿球")
            submit("红球")
            self.assertFalse(execute.call_args.args[1][0].alternative)
            submit("回到首站")
            self.assertEqual(execute.call_args.args[1][0].target,"red")
            submit("等待1秒，巡访红球和绿球")
            self.assertEqual([g.kind for g in execute.call_args.args[1]],["wait","patrol","partner"])

    def test_nonleading_and_followup_reorders(self):
        from duckagent.tests.test_r19 import Fake
        from duckagent.mission_r19 import run
        r = run("等待1秒，巡访红球和绿球",Fake(),followup=lambda:"巡访绿球和红球，回到首站")
        self.assertEqual(r["completed"],[1,3,2,5,4,6])
        self.assertEqual(r["visits"],["green","red","red","green","green"])

    def test_auditor_nonleading_swap_and_false_credit(self):
        from duckagent.sim_r19 import simulate
        from duckagent.audit_r19 import score, EXPECTED
        case=("s04","search",0,0.,"等待1秒，巡访红球和绿球","")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(EXPECTED,s04=(("gr",),3)):
            folder=Path(tmp)/"trial"
            r=simulate(case[4],folder)
            self.assertEqual(r["completed"],[1,3,2])
            self.assertTrue(score(folder,case,"memory")["passed"])
            e=next(e for e in r["events"] if e["kind"]=="receipt")
            e["dwell"]+=1
            (folder/"run.json").write_text(json.dumps(r),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"telemetry"):
                score(folder,case,"memory")

