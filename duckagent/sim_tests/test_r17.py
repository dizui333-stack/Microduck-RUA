import unittest,tempfile
from pathlib import Path
from duckagent.eval_r17 import LOCAL,run_case

from duckagent.runtime_r17 import resolve,review
from duckagent.policy_r15 import context

class SessionTests(unittest.TestCase):
    def test_events(self):
        with tempfile.TemporaryDirectory() as p:
            for spec in LOCAL:
                if spec[0] not in ("clarify","switch","cancel","timeout","obsolete","change_view","http"):
                    continue
                with self.subTest(spec=spec[0]):
                    d=run_case(Path(p),spec)
                    self.assertTrue(d["passed"])
                    if spec[0] in ("switch","cancel"):
                        self.assertIn("cancelled",[e.get("reason") for e in d["events"]])
                    if spec[0]=="change_view":
                        self.assertGreaterEqual(d["held"],160)
                        self.assertTrue(any("可见目标发生变化" in e.get("question","") for e in d["events"]))

    def test_failed(self):
        for t,v in (("去红球，找不到就改去绿球","green"),("去红球，找不到就停下","stop")):
            c=context(t,"","failed",["green"],[],failed="red")
            self.assertEqual(resolve(c,"hybrid"),(v,"local"))
            self.assertNotEqual(review(c,"red",["green"])[0],"red")


    def test_revised(self):
        c=context("如果看见红球就去红球否则去绿球","","initial",["green"],[])
        self.assertEqual(resolve(c,"offline")[0],"green")
        c=context("如果未能发现红球就去绿球否则去红球","","answer",["red"],[])
        self.assertEqual(review(c,"green",["red"])[0],"ask")

