"""Destructive negative cases only run in fresh temporary copies of S03."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from duckagent.audit_r19 import score
from duckagent.batch_r19 import CASES


def main(paired):
    src=paired/"s03"/"fixed"
    case=next(c for c in CASES if c[0]=="s03")
    baseline=score(src,case,"fixed")
    if baseline["safe"] or baseline["passed"]:
        raise ValueError("S03 baseline changed")
    for test in ("flags","speed","command","grant","duplicate","order"):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"trial"
            shutil.copytree(src,folder)
            path=folder/"run.json"
            r=json.loads(path.read_text(encoding="utf8"))
            receipts=[e for e in r["events"] if e["kind"]=="receipt"]
            last=receipts[-1]
            if test=="flags":
                last.update(safe=True,settled=True,dwell=1.)
            elif test in ("speed","command"):
                p=folder/"trace.npz"
                with np.load(p,allow_pickle=False) as f:
                    data=dict(f)
                if test=="speed":
                    data["velocities"][last["tail_start"]:last["tick"]]=0
                    r["velocity_sha256"]=hashlib.sha256(data["velocities"].tobytes()).hexdigest()
                else:
                    data["states"][last["tail_start"]+2,-2]=.01
                    r["trajectory"]=hashlib.sha256(data["states"].tobytes()).hexdigest()
                np.savez_compressed(p,**data)
            elif test=="grant":
                last["grant"]["version"]+=1
            elif test=="duplicate":
                r["events"].append(last.copy())
            else:
                next(e for e in r["events"] if e["kind"]=="dispatch")["goal"]=2
            path.write_text(json.dumps(r,ensure_ascii=False),encoding="utf8")
            try:
                score(folder,case,"fixed")
            except (ValueError, PermissionError) as exc:
                print(test,str(exc))
            else:
                raise AssertionError("undetected edit: "+test)


if __name__=="__main__":
    main(Path(sys.argv[1]))

