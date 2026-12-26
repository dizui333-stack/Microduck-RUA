"""Negative contracts. No simulator, network or archived data required."""
import unittest

from duckagent.core.authority import Authority
from duckagent.core.intents import answer_scope, resolve, review
from duckagent.mission_r19 import parse
from duckagent.policy_r15 import context
from duckagent.runtime_r17 import Mailbox


class IntentTests(unittest.TestCase):
    def test_cancel_has_priority(self):
        for suffix in ("取消任务", "撤销", "立即停下", "停", "算了"):
            mail = Mailbox()
            mail.submit("去红球")
            mail.submit("去绿球，找不到就改去红球，"+suffix, "cloud")
            self.assertEqual(mail.take().mode, "stop")
            with self.assertRaises(ValueError):
                mail.submit("去红球")

    def test_color_is_not_consent(self):
        for text in ("我不想去红球", "你能看见红球吗", "去绿球？", "别去绿球",
                     "眼前的球", "我还没决定要不要去绿球", "若有红球就别去绿球否则去红球"):
            ctx = context(text,"","initial",["green"],[])
            for mode in ("offline", "hybrid", "cloud"):
                self.assertEqual(resolve(ctx,mode), ("ask","local"), text)
            for proposal in ("red","green","green_red"):
                self.assertEqual(review(ctx,proposal,["green"])[0], "ask", text)

    def test_routing(self):
        for text,value in (("如果看得见红球就去红球否则去绿球","green"),
                           ("若没有看到红球，那么选择绿球，否则去红球。","green"),
                           ("靠近视野之外的那一颗球","red"),
                           ("先找红球，找不到就停止，禁止换球。","red"),
                           ("去绿球，找不到就停下","green")):
            c = context(text,"","initial",["green"],[])
            self.assertEqual(resolve(c,"hybrid"), (value,"local"),text)
            self.assertEqual(review(c,value,["green"])[0],value)
            self.assertEqual(review(c,value,["red"])[0],"ask")
        c = context("我想让你慢慢走到绿球旁边","","initial",["green"],[])
        self.assertEqual(resolve(c,"hybrid"), (None,"cloud"))
        self.assertEqual(review(c,"red",["green"])[0],"ask")

    def test_only_explicit_typed_fallback(self):
        self.assertEqual(answer_scope("去那颗球，找不到改去另一个"),"other")
        self.assertEqual(answer_scope("去那颗球，找不到改去另一个？"),"")
        self.assertEqual(answer_scope("去那颗球，找不到就停下"),"stop")


class AuthorityTests(unittest.TestCase):
    def setUp(self):
        self.auth = Authority(parse("去绿球，去红球"),7,"memory")
        self.auth.observe(20,["green","red"])
        self.kw = dict(version=7,goal=1,number=1,tick=20)
        self.action = dict(skill="approach",target="green")

    def test_bindings(self):
        for key,bad in (("version",6),("goal",2),("tick",21),("number",2),("goal",True)):
            with self.assertRaises(PermissionError):
                self.auth.consume(self.action,**{**self.kw,key:bad})
        for action in (dict(skill="find",target="green"),dict(skill="approach",target="red"),
                       dict(skill="wait",seconds=1), dict(self.action,extra=True)):
            with self.assertRaises(PermissionError):
                self.auth.consume(action,**self.kw)
        self.auth.revoke()
        with self.assertRaises(PermissionError):
            self.auth.consume(self.action,**self.kw)

    def test_once_only(self):
        grant = self.auth.consume(self.action,**self.kw)
        with self.assertRaises(PermissionError):
            self.auth.consume(self.action,**self.kw)
        receipt = dict(tick=40,ok=True,safe=True,stopped=True,settled=True,reason="goal_zone_settled")
        self.auth.finish(grant,receipt)
        with self.assertRaises(PermissionError):
            self.auth.finish(grant,receipt)
        self.assertEqual(self.auth.pending,[2])

    def test_wait(self):
        a = Authority(parse("等待1秒"),7,"memory")
        a.observe(20,[])
        for n in (True, 1.0, 2):
            with self.assertRaises(PermissionError):
                a.consume(dict(skill="wait",seconds=n),**self.kw)
        with self.assertRaises(PermissionError):
            a.extend(parse("去绿球"))

    def test_retry_only_once(self):
        a = Authority(parse("去绿球（允许重找一次）"),7,"memory")
        for n,skill in enumerate(("approach","find"),1):
            a.observe(n*20,["green"])
            g=a.consume(dict(skill=skill,target="green"),version=7,goal=1,number=n,tick=n*20)
            a.finish(g,dict(tick=n*20+15,ok=False,safe=True,stopped=True,settled=True,reason="target_lost"))
        a.observe(60,["green"])
        self.assertTrue(a.closed)
        self.assertIsNone(a.grant)

    def test_unsuccessful_stop_invalidates_remaining_goals(self):
        g=self.auth.consume(self.action,**self.kw)
        self.auth.finish(g,dict(tick=40,ok=True,safe=False,settled=False,stopped=True,reason="goal_zone_settled"))
        self.assertTrue(self.auth.closed)
        self.assertEqual(self.auth.visits,[])

