"""Recompute published results from the packaged episode rows, without simulation dependencies."""
from pathlib import Path
import csv, json
from collections import Counter

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "evidence"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(rows, key):
    require(all(r[key] in ("True", "False") for r in rows), key)
    return sum(r[key] == "True" for r in rows)


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def paired(rows, arms, n, key="name"):
    cases = {r[key] for r in rows}
    require(len(cases) == n and Counter((r[key], r["arm"]) for r in rows) ==
            Counter((c, a) for c in cases for a in arms), "Missing or duplicate paired case")
    return {a: [r for r in rows if r["arm"] == a] for a in arms}


def offline(out):
    scenarios = json.loads((out / "scenarios/summary.json").read_text(encoding="utf8"))
    extra = read(out / "holdout/results.csv")
    require(len({r["name"] for r in scenarios}) == len(scenarios) == 14, "scenario count")
    require(len({r["id"] for r in extra}) == len(extra) == 16, "holdout count")
    require(all(r["passed"] is True and r["zero"] and not r["contacts"] and not r["fallen"]
                for r in scenarios), "scenario regression")
    require(not count(extra, "wrong_motion") and not count(extra, "fallen") and not total(extra, "contacts"),
            "holdout motion regression")
    require(count(extra, "passed") >= 13, "holdout regression")
    return dict(scenarios=14, holdout=count(extra, "passed"), extra_ask=sum(
        r["actual"]=="ask" and r["expected"]!="ask" for r in extra))


def summary():
    def rows(name):
        return read(DATA/(name+".csv"))
    s={}
    for version,arms,n in (("r12",("lean","core","wide"),4),("r13","ABCD",8),
                           ("r14","ABCD",12),("r15","ACD",18),("r16","JSG",18)):
        data=rows(version)
        groups=paired(data,arms,n,"trial" if version in ("r12","r13") else "name")
        s[version]={}
        for a,g in groups.items():
            h=[r for r in g if r.get("group","reachable")=="reachable"]
            result=dict(passed=count(h,"success" if version=="r12" else "passed"),n=len(h))
            if version in ("r12","r14","r15"):
                result.update(tokens=total(g,"tokens"))
            if version in ("r14","r15"):
                result.update(calls=total(g,"calls"))
            if version=="r16":
                result.update(invalid=total(g,"invalid"),decisions=total(g,"decisions"))
            s[version][a]=result
    fixed=paired(rows("r13"),"ABCD",8,"trial")
    require({r["trial"]:r["trajectory"] for r in fixed["A"]}==
            {r["trial"]:r["trajectory"] for r in fixed["C"]},"R13 trace mismatch")
    pairs=rows("r16-pairs")
    require({r["name"] for r in pairs}=={r["name"] for r in rows("r16")},"S/G cases")
    require(len(pairs)==18 and count(pairs,"identical")==18 and total(pairs,"matched")==25,"S/G pairing")
    usage=rows("r16-usage")
    require(len(usage)==len({r["number"] for r in usage})==48,"API ledger")
    for mode in ("J","S"):
        group=[x for x in usage if x["mode"]==mode]
        require(len(group)==s["r16"][mode]["decisions"] and
                sum(x["code"]!="ok" for x in group)==s["r16"][mode]["invalid"],"invalid reply count")
    s["stress"]={a:dict(wrong=count(g,"wrong_motion"),extra=total(g,"extra_asks"))
                 for a,g in paired(rows("r16-offline"),"SG",18).items()}
    trials=rows("r17")
    actual=[r for r in trials if r["group"]=="live"]
    require(len(trials)==17 and len(actual)==3 and all(r["outcome"]=="done" for r in actual),"R17 evidence")
    samples=rows("r17-holdout")
    require(len(samples)==len({r["id"] for r in samples})==16,"utterances")
    require(sum(r["actual"]=="ask" and r["expected"]!="ask" for r in samples)==3,"extra asks")
    gui=json.loads((DATA/"r17-gui.json").read_text(encoding="utf8"))
    require(gui==dict(phases=["ready","ask","green","switch","stop","reset"],
                      calls=0,thread_stopped=True),"desktop smoke test")
    require(total(actual,"requests")==3 and {r["name"]:r["goals"] for r in actual}==
            dict(condition="green",unseen="red",natural="green"),"online goals")
    local=[r for r in trials if r["group"]=="verified"]
    require(len(local)==14 and {r["name"]:r["outcome"] for r in local}==dict(
        pair="done",clarify="done",switch="done",cancel="stopped",fallback="done",
        deny="stopped",unsafe="stopped",negation="done",bad_choice="choice",timeout="timeout",
        obsolete="done",invalid="reply",http="reply",change_view="choice"),"offline outcomes")
    s["r17"]=dict(online=len(actual),tokens=total(actual,"tokens"),held=total(actual,"held_ticks"),
                  holdout=count(samples,"passed"),wrong=count(samples,"wrong_motion"))
    return s


if __name__=="__main__":
    expected=json.loads((DATA/"metrics.json").read_text(encoding="utf8"))
    require(summary()==expected,"Published metrics do not match raw evidence")
    print(json.dumps(expected,ensure_ascii=False))

