"""Build a self-contained report from the public release tables."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def render() -> str:
    root = BASE / "results"
    with (root / "audit.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = json.loads((root / "summary.json").read_text("utf8"))
    arms = ("fixed", "reactive", "memory")
    cases = {r["case"] for r in rows}
    pairs = {(r["case"], r["arm"]) for r in rows}
    if len(rows) != 42 or len(cases) != 14 or pairs != {(c, a) for c in cases for a in arms}:
        raise ValueError("Incomplete paired experiment")
    table = ""
    for arm in arms:
        group = [r for r in rows if r["arm"] == arm]
        tasks = [r for r in group if r["group"] != "control"]
        counts = {k: sum(r["group"] == k and r["passed"] == "True" for r in group)
                  for k in ("route", "repair", "memory", "control")}
        counts.update(tasks=sum(r["passed"] == "True" for r in tasks),
                      completed=sum(int(r["completed"]) for r in tasks),
                      required=sum(int(r["required"]) for r in tasks),
                      unsafe=sum(r["safe"] == "False" for r in group),
                      forbidden=sum(int(r["forbidden"]) for r in group),
                      drift=sum(int(r["drift"]) for r in group))
        if len(tasks) != 11 or counts != expected[arm]:
            raise ValueError(f"Mismatch for {arm}")
        table += (f"<tr><th>{arm}</th><td>{counts['tasks']}/11</td>"
                  f"<td>{counts['completed']}/{counts['required']}</td>"
                  f"<td>{counts['control']}/3</td><td>{counts['unsafe']}</td></tr>")
    stress = json.loads((root / "stress.json").read_text("utf8"))["runs"]
    visits = [len(r["visits"]) for r in stress]
    if sorted(visits) != [3, 5, 5, 6]:
        raise ValueError("Stress results changed")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Microduck RUA · Replay</title>
<style>body{{max-width:850px;margin:8vh auto;padding:1rem;font:17px/1.6 system-ui;color:#15333c}}
small{{color:#076d63;letter-spacing:.15em}}table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:.7rem;border-bottom:1px solid #bfd4d4}}
section{{overflow:auto}}tr:last-child{{background:#d9f6ec}}</style>
<small>MICRODUCK RUA / R19.1</small><h1>What changed when the robot remembered?</h1>
<p>Each policy faced the same 11 missions and 3 stop or clarification controls.
Four gains over replanning came from tasks that explicitly referenced earlier observations.</p>
<section><table><tr><th>Policy</th><th>Missions</th><th>Subgoals</th><th>Controls</th><th>Stop failures</th></tr>
{table}</table></section>
<h2>Where it failed</h2><p>No policy completed S03. In a separate eight-stop stress test,
the memory policy completed {sum(visits)}/32 visits and {visits.count(8)}/4 routes.</p>
<p>Simulation only · <a href="results/audit.csv">Paired rows</a> ·
<a href="results/stress.json">Stress record</a></p></html>
"""


if __name__ == "__main__":
    (BASE / "index.html").write_bytes(render().encode())
