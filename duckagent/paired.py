"""Seed-level paired cluster bootstrap with strict duplicate/missing/binary checks.

Generalized from RUA v0.2 paired.py without hardcoded paths or method names.
"""

from __future__ import annotations

import csv
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence


def load_episode_rows(csv_path: Path) -> list[dict[str, Any]]:
    """Read episode rows from a CSV file."""
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _parse_int_strict(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be bool: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} is empty")
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be integer, got {value!r}") from exc
    raise ValueError(f"{field_name} must be integer, got {type(value).__name__}")


def paired_bootstrap(
    rows: Iterable[Mapping[str, Any]],
    *,
    new_method: str,
    reference_method: str,
    metric_col: str = "end_success",
    case_col: str = "case",
    seed_col: str = "seed",
    method_col: str = "method",
    cases: Sequence[str] | None = None,
    n_resamples: int = 10000,
    rng_seed: int = 42,
    binary: bool = True,
) -> dict[str, Any]:
    """Compute whole-seed cluster paired bootstrap delta (in percentage points) and 95% CI.

    Validates strictly:
    - No duplicate (case, seed, method) rows (never silently overwrites).
    - No missing pairs across compared methods or unbalanced (case, seed) grid.
    - Binary metric values in {0, 1} when binary=True.
    """
    if new_method == reference_method:
        raise ValueError("new_method and reference_method must be distinct")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 40:
        raise ValueError("n_resamples must be an integer >= 40")

    allowed_cases = set(cases) if cases is not None else None
    index: dict[tuple[str, int, str], int] = {}
    all_keys_seen: set[tuple[str, int, str]] = set()
    compared = {new_method, reference_method}

    for row_idx, row in enumerate(rows):
        for req_col in (case_col, seed_col, method_col, metric_col):
            if req_col not in row:
                raise ValueError(f"row {row_idx} missing required column {req_col!r}")
        case = str(row[case_col]).strip()
        if not case:
            raise ValueError(f"row {row_idx} has empty {case_col!r}")
        if allowed_cases is not None and case not in allowed_cases:
            continue
        seed = _parse_int_strict(row[seed_col], field_name=seed_col)
        method = str(row[method_col]).strip()
        if not method:
            raise ValueError(f"row {row_idx} has empty {method_col!r}")

        key = (case, seed, method)
        if key in all_keys_seen:
            raise ValueError(f"duplicate (case, seed, method) entry: {key}")
        all_keys_seen.add(key)

        if method not in compared:
            continue

        val = _parse_int_strict(row[metric_col], field_name=metric_col)
        if binary and val not in (0, 1):
            raise ValueError(
                f"non-binary metric value for {key} in {metric_col!r}: {val!r}"
            )
        index[key] = val

    if not index:
        raise ValueError(
            f"no matching rows found for methods ({new_method!r}, {reference_method!r})"
        )

    observed_cases = sorted({k[0] for k in index})
    if allowed_cases is not None:
        missing_cases = sorted(allowed_cases - set(observed_cases))
        if missing_cases:
            raise ValueError(f"missing requested cases: {missing_cases}")
        observed_cases = sorted(allowed_cases)
    observed_seeds = sorted({k[1] for k in index})

    # Verify complete balanced pairing across every (case, seed) for both methods
    missing_pairs: list[tuple[str, int, str]] = []
    for c in observed_cases:
        for s in observed_seeds:
            for m in (new_method, reference_method):
                if (c, s, m) not in index:
                    missing_pairs.append((c, s, m))
    if missing_pairs:
        preview = missing_pairs[:5]
        raise ValueError(
            f"missing {len(missing_pairs)} paired entries (first examples: {preview})"
        )

    gains = 0
    losses = 0
    ties = 0
    flip_episodes: list[dict[str, Any]] = []
    z: list[int] = []
    for s in observed_seeds:
        seed_delta = 0
        for c in observed_cases:
            d = index[(c, s, new_method)] - index[(c, s, reference_method)]
            seed_delta += d
            if d > 0:
                gains += 1
                flip_episodes.append({"case": c, "seed": s, "delta": d})
            elif d < 0:
                losses += 1
                flip_episodes.append({"case": c, "seed": s, "delta": d})
            else:
                ties += 1
        z.append(seed_delta)

    scale = 100.0 / (len(observed_seeds) * len(observed_cases))
    rng = random.Random(rng_seed)
    deltas = sorted(
        scale * sum(rng.choices(z, k=len(z))) for _ in range(n_resamples)
    )
    lo_idx = max(0, int(round(0.025 * n_resamples)) - 1)
    hi_idx = min(n_resamples - 1, int(round(0.975 * n_resamples)) - 1)

    return {
        "new": new_method,
        "reference": reference_method,
        "metric": metric_col,
        "n_seeds": len(observed_seeds),
        "n_cases": len(observed_cases),
        "n_pairs": len(observed_seeds) * len(observed_cases),
        "delta_pp": round(sum(z) * scale, 3),
        "interval": [round(deltas[lo_idx], 3), round(deltas[hi_idx], 3)],
        "gains": gains,
        "losses": losses,
        "ties": ties,
        "flip_episodes": flip_episodes,
    }


def paired_bootstrap_from_csv(
    csv_path: Path,
    *,
    new_method: str,
    reference_method: str,
    metric_col: str = "end_success",
    cases: Sequence[str] | None = None,
    n_resamples: int = 10000,
    rng_seed: int = 42,
    binary: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper loading rows from CSV and running paired_bootstrap."""
    rows = load_episode_rows(csv_path)
    return paired_bootstrap(
        rows,
        new_method=new_method,
        reference_method=reference_method,
        metric_col=metric_col,
        cases=cases,
        n_resamples=n_resamples,
        rng_seed=rng_seed,
        binary=binary,
    )


__all__ = [
    "load_episode_rows",
    "paired_bootstrap",
    "paired_bootstrap_from_csv",
]
