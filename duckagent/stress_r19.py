"""Separate horizon stress test. Eight visits, no per-task reset or relaxed stop criteria."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .batch_r19 import sources


def test_limit(job):
    from .sim_r19 import simulate
    base,scene,first=job
    pair=("红球","绿球") if first=="red" else ("绿球","红球")
    text="，".join("去"+c for c in pair*4)
    r=simulate(text,base/(scene+"-"+first),scene=scene)
    expected=(["red","green"] if first=="red" else ["green","red"])*4
    if r["visits"]!=expected[:len(r["completed"])] or len(r["completed"])!=len(set(r["completed"])):
        raise RuntimeError("wrong prefix")
    return {k:r[k] for k in ("scene","text","reason","visits","sim_s","actions","contacts","fallen","trajectory")}


def stress(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(test_limit,[(out,s,c) for s in ("search","swapped") for c in ("red","green")]))
    (out/"summary.json").write_text(json.dumps(dict(sources=sources(),runs=rows),
                                               ensure_ascii=False,indent=2),encoding="utf8")
    for row in rows:
        print(row["scene"],row["reason"],row["visits"],row["sim_s"])


if __name__=="__main__":
    import sys
    stress(sys.argv[1])

