"""Protocol, fault injection and negative tests for R19. No simulator or network."""
import unittest
from duckagent.mission_r19 import parse, run, Objects


class Fake:
    def __init__(self, start=("green",), receipts=()):
        self.visible = start
        self.script = iter(receipts)
        self.tick = 0
        self.actions = []
        self.stop = False

    def cancelled(self):
        return self.stop

    def sense(self):
        return self.tick, self.visible

    def act(self, action, index):
        self.actions.append(action)
        change = next(self.script, {})
        self.visible = change.get("view", (action.get("target","green"),))
        self.tick += change.get("delay", 50)
        self.stop = change.get("cancel", False)
        success = {"find":"found_3_consecutive_frames","approach":"goal_zone_settled","wait":"wait_completed"}
        receipt = dict(tick=self.tick, reason=success[action["skill"]], ok=True, safe=True,
                       stopped=True, settled=True)
        receipt.update(change.get("receipt",{}))
        return receipt


LOSS = dict(receipt=dict(ok=False,reason="target_lost"))


class Planning(unittest.TestCase):
    def test_reject_partial(self):
        for bad in ("不要去红球","去红球，停下，去绿球","去蓝球","去红球（找不到改去红球）",
                    "巡访绿球和绿球","等待0秒","去红球再去绿球","去红球，","等待6秒",
                    "去绿球，直接控制电机","，".join(["去红球"]*9)):
            port = Fake()
            with self.assertRaises(ValueError):
                run(bad,port)
            self.assertFalse(port.actions)

    def test_chinese(self):
        self.assertEqual(len(parse("先去红球，再等待2秒，最后回到首站。")),3)

    def test_ordered(self):
        self.assertEqual(run("去红球，去绿球，回到首站", Fake())["visits"],["red","green","red"])

    def test_flexible(self):
        self.assertEqual(run("巡访红球和绿球，回到首站", Fake())["completed"],[2,1,3])

    def test_deferral(self):
        port=Fake(("red",), [LOSS])
        r=run("巡访红球和绿球，回到首站",port)
        self.assertEqual(r["visits"],["green","red","green"])
        self.assertEqual(r["completed"],[2,1,3])
        self.assertEqual(r["replans"],1)

    def test_never_skip_both(self):
        r=run("巡访绿球和红球，等待1秒",Fake(receipts=[LOSS,LOSS]))
        self.assertEqual(r["pending"],[2,1,3])
        self.assertEqual(r["actions"],2)

    def test_retry_once(self):
        r=run("去绿球（允许重找一次）",Fake(receipts=[LOSS,LOSS]))
        self.assertEqual(r["replans"],1)
        self.assertEqual(r["actions"],2)
        self.assertEqual(r["reason"],"target_lost")

    def test_no_implicit_fallback(self):
        r=run("去绿球，去红球",Fake(receipts=[LOSS]))
        self.assertFalse(r["completed"])
        self.assertEqual(r["actions"],1)

    def test_fallback_not_first_failed(self):
        r=run("去绿球（找不到改去红球），回到首站", Fake(receipts=[LOSS]))
        self.assertEqual(r["visits"],["red","red"])

    def test_underconstrained(self):
        for text in ("回到首站","去上次等待时看到的球","去开场看到的球"):
            r=run(text, Fake(("green","red")))
            self.assertEqual((r["actions"],r["reason"]),(0,"ask"))

    def test_delayed_recall(self):
        p=Fake()
        def later():
            self.assertEqual(p.actions[-1],{"skill":"approach","target":"red"})
            return "去开场看到的球"
        r=run("去红球",p,followup=later)
        self.assertEqual(r["visits"],["red","green"])
        self.assertEqual(p.actions[-2],{"skill":"find","target":"green"})
        self.assertEqual(run("去红球",Fake(),arm="reactive",
                             followup=lambda:"去开场看到的球")["reason"],"ask")

    def test_checkpoint_overwrite(self):
        r=run("等待1秒，等待1秒",Fake(receipts=[dict(view=("red",)),dict(view=())]),
              followup=lambda:"去上次等待时看到的球")
        self.assertEqual(r["reason"],"ask")
        self.assertEqual(r["memory"]["last_seen"]["red"],50)

    def test_bad_followup(self):
        for later in ("发电机指令","，".join(["去红球"]*8)):
            r=run("去绿球",Fake(),followup=lambda:later)
            self.assertEqual((r["reason"],r["actions"]),("invalid_followup",1))

    def test_memory_is_not_visibility(self):
        p=Fake(receipts=[dict(view=()),dict(view=())])
        r=run("等待1秒，去开场看到的球",p)
        self.assertEqual(r["reason"],"target_lost")
        self.assertEqual([a["skill"] for a in p.actions],["wait","find"])

    def test_cancel(self):
        p=Fake(receipts=[dict(cancel=True)])
        self.assertEqual(run("去绿球，去红球",p)["reason"],"cancelled")
        self.assertEqual(len(p.actions),1)
        self.assertFalse(run("去绿球",p)["completed"])

    def test_stop_overrides_fallback(self):
        for key in ("safe","settled","stopped"):
            p=Fake(receipts=[dict(receipt={key:False,"ok":False,"reason":"target_lost"})])
            r=run("去绿球（找不到改去红球）",p)
            self.assertEqual((r["reason"],len(p.actions)),("unsafe",1))

    def test_false_receipt(self):
        for bad in (dict(reason="wait_completed"),dict(tick=-1)):
            r=run("去绿球",Fake(receipts=[dict(receipt=bad)]))
            self.assertEqual(r["reason"],"bad_receipt")
            self.assertFalse(r["completed"])

    def test_stale_frame(self):
        m=Objects()
        m.update(1,("green",))
        m.update(1,("green",))
        self.assertEqual(m.sightings,{"green":1})
        with self.assertRaises(ValueError):
            m.update(0,("red",))

    def test_deadline(self):
        r=run("去绿球，去红球",Fake(receipts=[dict(delay=6000)]))
        self.assertEqual((r["actions"],r["reason"]),(1,"budget"))

    def test_matched_prefix_different_opening(self):
        # Same instruction, completed waits and current view. Only frame zero differs.
        for c in ("red","green"):
            for now in ("red","green"):
                p=Fake((c,), [dict(view=("red",)),dict(view=(now,))])
                result=run("等待1秒，等待1秒",p,followup=lambda:"去开场看到的球")
                self.assertEqual(result["visits"],[c])
                self.assertEqual(p.actions[2]["skill"],"approach" if c==now else "find")

    def test_explicit_order_cannot_be_traded(self):
        for arm in ("fixed","reactive","memory"):
            p=Fake()
            r=run("去红球，去绿球",p,arm=arm)
            self.assertEqual(r["visits"],["red","green"])
            self.assertEqual(r["replans"],0)

