# Microduck RUA

[![Offline CI](https://github.com/dizui333-stack/Microduck-RUA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dizui333-stack/Microduck-RUA/actions/workflows/ci.yml)

**How should a simulated walking robot respond when its user changes their mind mid-task?** This project translates constrained Chinese commands into red and green target skills, checks authorization at execution time and records what happened in simulation.

## Motivation

A user asks the robot to approach green, then switches to red while a previous response is still in flight. Executing that late response would move the robot toward the wrong target. R19.1 separates interpretation from permission to act, and tests cancellation, ambiguous references and recovery in a two-colour world.

## Architecture

```mermaid
flowchart TD
  UI[Desktop mailbox] --> I[Intent and revision]
  CLI[Batch scenarios] --> I
  I --> D[Shared dispatcher]
  D --> P[Mission policy]
  P --> G[Single-use skill grant]
  G --> S[MuJoCo session]
  S -->|Observation and receipt| P
  S --> T[Velocity and event audit]
  I -->|Cancel or replace| G
```

- [Mailbox](duckagent/runtime_r17.py) prioritizes cancellation. [Intent handling](duckagent/core/intents.py) limits what a clarification can inherit.
- [Authority](duckagent/core/authority.py) binds a skill to the current revision, goal, action number and observation tick. [Dispatch](duckagent/core/dispatch.py) checks cancellation before acting. This is an in-process contract with a trusted simulator.
- [Mission policies](duckagent/mission_r19.py) compare a fixed sequence, feedback replanning and feedback with snapshot memory. [Telemetry](duckagent/core/telemetry.py) samples motion separately from the controller.

## Verified metrics

These are historical simulation results checked against the packaged rows. The offline commands below recompute the tables without rerunning physics.

| Policy | Missions completed | Subgoals | Expected stops or questions | Failed stop checks |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 3/11 | 21/34 | 3/3 | 1 |
| Feedback | 6/11 | 28/34 | 3/3 | 0 |
| Feedback + memory | 10/11 | 32/34 | 3/3 | 0 |

**R19 verified / R19.1 paired.** The two [audit tables](results/audit.csv) were byte-identical. Count the 14 scenarios × 3 policies once. The earlier R19 paired batch had an ineffective layout offset and is excluded. All four gains over feedback occurred on explicit snapshot references (S10, S11, S12, S14). Every policy failed S03. The fixed policy missed the stop threshold and both adaptive policies lost sight of the target.

**R17 regression.** All 14 [offline scenarios](evidence/r17.csv) met their expected outcomes, including safe stops and mocked service failures. The [language regression](evidence/r17-holdout.csv) matched 13/16 commands with three unnecessary clarification requests and zero wrong motions. These phrases were already seen.

**Longer routes.** The separate [eight-stop stress test](results/stress.json) completed 19/32 visits and **0/4 full routes**. The small, hand-authored suite does not establish real-world robot safety or general language understanding.

## Quickstart · offline

Run from the repository root with Python 3.12. Only the standard library is required for these commands. No keys, models or simulator downloads are needed.

```sh
python -B microduck.py verify
python -B -m unittest discover -s checks
python -B -m unittest discover -s duckagent/tests
```

Open [index.html](index.html) locally or run `python microduck.py report`. Verification checks the evidence manifest, recomputes R12–R17 summaries and compares the rendered R19.1 tables to the saved report. One optional v0.2 parity test skips without an external archive. [CI](.github/workflows/ci.yml) runs these suites and scoped type checks.

## Optional desktop simulation

This step requires network access for setup, Python 3.12 with Tk, OpenGL and the external S288 assets. Use a separate virtual environment. The release targets Windows desktop.

```sh
git clone https://github.com/zj281136/microduck-s288.git microduck-s288
git -C microduck-s288 checkout --detach af7c3e9a0093bfa2f3b2ca969405919b7db0c756
python -m pip install -r requirements.txt
python microduck.py doctor
python microduck.py demo
```

In the two-ball scene, enter **去那颗球**, clarify with **绿球**, then interrupt with **改去红球**. Press Esc to stop. Stay in local mode for offline operation. The optional cloud adapters are outside the verification path.

## Provenance and licensing

Based on the R19.1 source release. The public report is regenerated from tables. Raw trajectories, screenshots, model files and later training branches are excluded. The project covers decision logic, orchestration and evaluation. It uses the upstream gait policy without training it.

Original contributions are [MIT licensed](LICENSE). Robot descriptions, meshes, calibration and ONNX weights remain with [microduck-s288](https://github.com/zj281136/microduck-s288/tree/af7c3e9a0093bfa2f3b2ca969405919b7db0c756). See the upstream [NOTICE](https://github.com/zj281136/microduck-s288/blob/af7c3e9a0093bfa2f3b2ca969405919b7db0c756/NOTICE.md) and [third-party notices](https://github.com/zj281136/microduck-s288/blob/af7c3e9a0093bfa2f3b2ca969405919b7db0c756/THIRD_PARTY_NOTICES.md). [S288 simulation](duckagent/sim_s288.py) credits Rhoban BAM. Interface experiments drew inspiration from [Lento](https://arxiv.org/abs/2612.18627) and [RPent](https://github.com/RLinf/RPent).
