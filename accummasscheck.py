"""Find unequal microbatch reduction bias before training."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

__version__ = "0.1.0"


def num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected finite number")
    return float(value)


def integer(value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"expected integer between {lo} and {hi}")
    return value


def rows(data, key):
    value = data[key]
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{key} must be a list of objects")
    return value


def report(ok, summary, details):
    return {"schema_version": 1, "ok": bool(ok), "summary": summary, "details": details}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


PROJECT = "AccumMassCheck"
TAGLINE = "Find unequal microbatch reduction bias before training."


def _worker_layout(update, batches):
    """Validate one synchronized, equally averaged optimizer step."""
    if "worker_count" not in update:
        if any("worker" in batch for batch in batches):
            raise ValueError("worker requires worker_count")
        return 1, None
    size = integer(update["worker_count"], 1, 10**6)
    if size > len(batches):
        raise ValueError("missing worker contributions")
    units = [0] * size
    for batch in batches:
        worker = integer(batch.get("worker"), 0, size - 1)
        units[worker] += integer(batch["count"], 1, 10**12)
    if 0 in units:
        raise ValueError("missing worker contributions")
    return size, units


def analyze(data, base_dir):
    tol = num(data.get("tolerance", 1e-6))
    if tol < 0:
        raise ValueError("negative tolerance")
    seen = set()
    out = []
    bad = 0
    for u in rows(data, "updates"):
        k = u["id"]
        mb = rows(u, "microbatches")
        if not isinstance(k, str) or not k or k in seen or not mb:
            raise ValueError("invalid update")
        seen.add(k)
        workers, worker_units = _worker_layout(u, mb)
        parsed = []
        for b in mb:
            n = integer(b["count"], 1, 10**12)
            s = num(b["scale"])
            r = b["reduction"]
            if s < 0 or r not in ("mean", "sum"):
                raise ValueError("invalid loss scale")
            parsed.append((n, s, r))
        total = sum(n for n, _, _ in parsed)
        detail = []
        mass = 0
        for i, (n, s, r) in enumerate(parsed):
            unit = s / n if r == "mean" else s
            unit /= workers
            ratio = num(unit * total)
            mass = num(mass + unit * n)
            detail.append(
                {
                    "microbatch": i,
                    "count": n,
                    "applied_scale": s,
                    "ideal_scale": (n if r == "mean" else 1) * workers / total,
                    "unit_gain": ratio,
                    "pass": abs(ratio - 1) <= tol,
                }
            )
            if worker_units is not None:
                detail[-1]["worker"] = mb[i]["worker"]
        failed = sum(not x["pass"] for x in detail)
        bad += failed
        out.append(
            {
                "id": k,
                "units": total,
                "actual_mass": mass,
                "bad_microbatches": failed,
                "microbatches": detail,
            }
        )
        if worker_units is not None:
            out[-1]["worker_units"] = worker_units
    if not out:
        raise ValueError("need updates")
    return report(not bad, {"updates": len(out), "bad_microbatches": bad}, {"updates": out})


def main(argv=None):
    parser = argparse.ArgumentParser(description=TAGLINE)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("input", type=Path, help="UTF-8 JSON input")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON")
    ns = parser.parse_args(argv)
    try:
        data = json.loads(
            ns.input.read_text(encoding="utf-8"),
            object_pairs_hook=_object,
            parse_constant=_constant,
        )
        if not isinstance(data, dict):
            raise ValueError("input must be JSON object")
        result = analyze(data, ns.input.parent)
        rendered = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2)
    except (ValueError, KeyError, TypeError, OverflowError, OSError, RecursionError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if ns.json:
        print(rendered)
    else:
        print(f"{PROJECT}  |  {'PASS' if result['ok'] else 'REVIEW'}")
        for key, val in result["summary"].items():
            print(f"  {key:<26} {val}")
        print("  use --json for diagnostic details")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
