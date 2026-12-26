"""One entry point for the R19 offline study. Never requests a model credential."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp
import threading

from .mission_r19 import ARMS, parse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run","batch","audit","test","report"))
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", choices=ARMS, default="memory")
    p.add_argument("--scene", default="returning",
                   choices=("search","swapped","lost","returning","both","recover","late_loss"))
    p.add_argument("--text", default="巡访红球和绿球，回到首站")
    extra = p.add_mutually_exclusive_group()
    extra.add_argument("--then")
    extra.add_argument("--interactive", action="store_true")
    p.add_argument("--jobs",type=int, choices=(1,2,3),default=2)
    args=p.parse_args()
    base=Path(__file__).resolve().parents[1]
    if args.command=="test":
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","duckagent/tests",
                        "-p","test_r19.py"],cwd=base,check=True)
        return
    if args.command in ("audit","report") and args.out is None:
        p.error("specify the existing batch with --out")
    out=args.out or Path(mkdtemp(prefix="microduck19-"))/args.command
    print(out.resolve(),flush=True)
    if args.command=="run":
        parse(args.text)
        import microduck
        microduck.check_files("frozen.json")
        from .sim_r19 import simulate
        stop=threading.Event()
        def interrupt(*_):
            stop.set()
        def followup():
            if not args.interactive:
                return args.then
            print("前序任务完成。回车结束，或输入追加指令。",flush=True)
            try:
                return input().strip()
            except EOFError:
                return ""
        original=signal.signal(signal.SIGINT,interrupt)
        try:
            result=simulate(args.text,out,arm=args.arm,scene=args.scene,followup=followup,
                            cancelled=stop.is_set)
        finally:
            signal.signal(signal.SIGINT,original)
        for e in result["events"]:
            if e["kind"] in ("complete","recall","replan","receipt"):
                print(e)
        print({k:result[k] for k in ("reason","visits","replans","sim_s","contacts","fallen")})
        if result["reason"]!="done":
            raise SystemExit(2)
        return
    if args.command=="batch":
        import microduck
        microduck.check_files("frozen.json")
        from .batch_r19 import batch
        batch(out,args.jobs)
    from .audit_r19 import audit
    results=audit(out)
    print(json.dumps(results,indent=2))
    if args.command!="audit":
        from .report_r19 import build
        build(out)


if __name__=="__main__":
    main()

