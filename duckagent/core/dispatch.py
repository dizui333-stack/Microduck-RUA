"""The only skill dispatch boundary shared by the live UI and offline missions."""
from dataclasses import asdict
from .authority import Authority
from .telemetry import VelocityLog, audit_receipt
from ..mission_r19 import COLORS, MAX_GOALS, parse, run_goals


class Revoked(Exception):
    pass


class Port:
    def __init__(self, session, cancelled, *, goals, version, arm, log, notify=None):
        self.session = session
        self.cancelled = cancelled
        self.authority = Authority(goals,version,arm)
        self.log = log
        self.notify = notify or (lambda *a,**kw:None)
        self.frames = []

    def sense(self):
        w = self.session.world
        rgb = w.image()
        self.frames.append((w.tick, len(w.frames)-1))
        colors = tuple(c for c in COLORS if w.algorithms.detect(rgb,c))
        self.authority.observe(w.tick,colors)
        return w.tick,colors

    def check_live(self):
        if self.cancelled():
            self.authority.revoke()
            raise Revoked()
        if self.session.closed:
            raise PermissionError("closed session")

    def act(self, action, index, *, version=None, goal=None, number=None):
        self.check_live()
        w = self.session.world
        if type(index) is not int or index != len(self.authority.goals)-len(self.authority.pending)+1:
            raise PermissionError("invalid execution index")
        grant = self.authority.consume(action,version=version,goal=goal,number=number,tick=w.tick)
        self.notify("skill",skill=grant.skill,target=grant.target,seconds=grant.seconds,
                    grant=asdict(grant))
        self.check_live()
        rec = self.session.act(grant.action(),index)
        stop = self.session.actions[-1]["stop"]
        s = dict(tick=w.tick,ok=bool(rec["ok"]),reason=rec["reason"],
                 safe=bool(rec["safe"] and stop["tail_all_zero_commands"]),
                 settled=bool(rec["settled"]),stopped=bool(rec["stopped"]),
                 tail_start=stop["tail_start_tick"],dwell=float(stop["tail_max_dwell_s"]),
                 grant=asdict(grant))
        if w.tick <= grant.tick or len(self.log.rows)!=w.tick:
            raise RuntimeError("non-advancing or incomplete physics")
        audit_receipt(w.trace,self.log.array(),s)
        self.authority.finish(grant,s)
        self.notify("receipt",reason=s["reason"],safe=s["safe"],target=grant.target,
                    settled=s["settled"],zero=s["stopped"],hold=s["dwell"],
                    tail_start=s["tail_start"],grant=s["grant"])
        return s


def execute(session, goals, *, cancelled, version, arm="memory", followup=None,
            log=None, notify=None):
    """Only the host constructs this port. The planner cannot append a grant via a skill."""
    if log is None:
        log = VelocityLog(session.world)
    port = Port(session,cancelled,goals=goals,version=version,arm=arm,log=log,notify=notify)

    def extend():
        text = followup()
        if text and not cancelled():
            try:
                extra = parse(text)
            except ValueError:
                return text
            if len(goals)+len(extra)<=MAX_GOALS:
                port.authority.extend(extra)
        return text

    try:
        report = run_goals(goals,port,arm=arm,followup=extend if followup else None,version=version)
        if report["reason"]=="done" and (port.authority.pending or port.authority.closed):
            raise PermissionError("premature completion")
        return report,port.frames,log
    finally:
        port.authority.revoke()

