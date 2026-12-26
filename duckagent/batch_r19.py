"""Inputs only. No expected outputs travel to simulation workers."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .mission_r19 import ARMS

# id, perturbation, additional lag in physics ticks, y shift, initial instruction, later instruction
CASES = (
    ("s01","search",0,0., "去绿球，去红球，回到首站", ""),
    ("s02","swapped",0,0., "去绿球，去红球，回到首站，去红球", ""),
    ("s03","search",3,.04, "巡访红球和绿球，回到首站", ""),
    ("s04","swapped",0,-.04, "巡访绿球和红球，等待1秒，回到首站", ""),
    ("s05","lost",0,0., "去红球（找不到改去绿球），等待2秒", ""),
    ("s06","returning",0,0., "巡访红球和绿球，回到首站", ""),
    ("s07","returning",0,0., "去红球（允许重找一次），去绿球", ""),
    ("s08","late_loss",0,0., "去绿球，去红球，回到首站", ""),
    ("s09","lost",0,0., "去红球，去绿球，回到首站", ""),
    ("s10","search",0,0., "去绿球，去红球", "去开场看到的球"),
    ("s11","swapped",0,0., "去红球，去绿球", "去开场看到的球"),
    ("s12","search",0,0., "等待2秒，去红球", "去上次等待时看到的球"),
    ("s13","both",0,0., "等待1秒", "去开场看到的球"),
    ("s14","search",0,.06, "去红球，等待1秒，去绿球", "去上次等待时看到的球"),
)


def worker(job):
    from .sim_r19 import simulate
    out, case, arm = job
    name, scene, lag, shift, text, later = case
    r = simulate(text, out/name/arm, arm=arm, scene=scene, lag=lag, shift=shift,
                 followup=(lambda: later) if later else None)
    return name, arm, r["reason"], r["visits"], r["sim_s"]


def sources():
    return {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ("mission_r19.py","sim_r19.py","batch_r19.py","core/authority.py","core/dispatch.py","core/telemetry.py")}


def batch(out, jobs=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(cases=CASES, arms=ARMS, sources=sources())
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(worker, [(out, case, arm) for case in CASES for arm in ARMS]):
            print(*row,flush=True)
    if sources() != manifest["sources"]:
        raise RuntimeError("source changed during run")


if __name__=="__main__":
    import sys
    batch(sys.argv[1],3)

