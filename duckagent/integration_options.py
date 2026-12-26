"""Per-run dependencies for composed skills. No global detector replacement."""
class PlanAlgorithms:
    def __init__(self, mode, baseline):
        if mode not in ("baseline", "enhanced"):
            raise ValueError("unknown navigation mode")
        self.mode = mode
        self.detector = baseline
        self.policy = None
        self.calls = self.scans = 0
        self.switches = []
        if mode == "enhanced":
            from .vision_hybrid_f9 import detect_detail
            self.detector = detect_detail

    def detect(self, rgb, color):
        self.calls += 1
        result = self.detector(rgb, color)
        if self.mode == "baseline":
            return result
        return result.result

    def start(self, step):
        self.policy = None
        if step.skill == "find" and self.mode == "enhanced":
            from .turn_adaptive import AdaptiveTurnSearchPolicy
            self.policy = AdaptiveTurnSearchPolicy()

    def tick(self, t, cmd, wz):
        if self.policy:
            self.policy.record_angular_rate(time_s=t, cmd_wz=cmd, body_wz_radps=wz)

    def observe(self, t, obs):
        if self.policy:
            self.policy.observe_detection(time_s=t, detected=bool(obs and obs.visible))

    def scan(self, t, args, obs, step, seq):
        self.scans += 1
        if not self.policy:
            return args
        decision = self.policy.decide_scan_wz(
            time_s=t, base_wz=args["wz"], detected=bool(obs and obs.visible))
        if decision.switch_event:
            self.switches.append(dict(step=step, seq=seq, **decision.to_dict()))
        return dict(args, wz=decision.wz)

    def report(self):
        return dict(mode=self.mode, detector_calls=self.calls, scan_calls=self.scans,
                    switches=self.switches, detector=self.detector.__module__,
                    search="adaptive" if self.mode=="enhanced" else "fixed")

