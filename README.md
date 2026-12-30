<div align="center">

<img src="assets/banner.svg" alt="AccumMassCheck · How averaging a 3-token worker with a 1-token worker changes token weights" width="100%"/>

**Check how much each token contributes when microbatches or workers have unequal valid counts.**

**English** · [简体中文](README.zh-CN.md)

[Why AccumMassCheck?](#why-accummasscheck) · [Quick Start](#quick-start) · [How the Math Works](#how-the-math-works) · [Integration Recipes](#integration-recipes) · [Input & Output Contract](#input--output-contract) · [Scope & Limits](#scope--limits)

</div>

A loss scale can sum to **1.0** while one token counts twice. Inspect the gain of each token before you spend a training run on a biased update.

## One minute · Two workers, unequal token counts

Two ranks contribute 3 and 1 valid tokens. Each backpropagates its local mean with `scale: 1`. After averaging, the last token gets twice its global-mean weight.

Run from the checkout with Python 3.11+. No install needed.

```bash
python accummasscheck.py examples/rank_tail.json --json
```

[Input](examples/rank_tail.json) · [Full report](examples/rank_tail.report.json) · Exit `1` · `details.updates[0].microbatches[1]`

```json
{
  "microbatch": 1,
  "count": 1,
  "applied_scale": 1.0,
  "ideal_scale": 0.5,
  "unit_gain": 2.0,
  "pass": false,
  "worker": 1
}
```

Set `worker_count` on an update when gradients are averaged across equally weighted workers. Tag **every** microbatch with a zero-based `worker` and supply its scale **before** averaging. Each worker must contribute. `worker_units` follows rank order. For this step, use mean scales **1.5 and 0.5**. For a sum use `worker_count / total_units`. Omit both fields for the original single-stream calculation. Uneven participation and custom communication hooks require separate modeling.

## Why AccumMassCheck?

Gradient accumulation looks deceptively simple—divide each microbatch's mean loss by the number of accumulation steps `K` and call `.backward()`. Yet whenever microbatches contain **different numbers of valid samples or unmasked tokens**, naive `loss.mean() / K` silently corrupts the training objective:

- **Variable-length LLM / SFT batches**: Masked padding or prompt tokens mean microbatch 0 may contribute `1,800` loss tokens while microbatch 1 contributes only `450`. Dividing both mean losses by `2` gives tokens in the shorter microbatch **4× the gradient weight** of tokens in the longer one.
- **Unpadded tail batches at epoch boundaries**: A final microbatch with `1` sample alongside a full microbatch of `3` samples—both scaled by `0.5`—gives the tail sample **`2.0×` ideal weight** (`3×` relative to earlier samples), even though the sum of loss scales equals `1.0`.
- **Early flush / mismatched divisor**: Stopping an accumulation window early (e.g., 3 microbatches accumulated while dividing by `K = 4`) leaves `actual_mass = 0.75`, silently shrinking the effective learning rate on boundary steps.
- **Mixed `mean` and `sum` reductions**: Combining per-microbatch `mean` and `sum` reductions without normalizing against total contributing units introduces subtle scale drift that passes unit tests checking only loss finiteness.

**AccumMassCheck** checks your accumulation schedule deterministically offline. Given each microbatch's contributing unit count, reduction mode (`mean` or `sum`), and combined scalar multiplier, it computes the **exact ideal scale**, **per-unit relative gain**, and **effective total mass**—with **zero runtime dependencies, no GPU, and no network calls**.

<p align="center">
  <img src="assets/bias-diagram.svg" alt="Naive 1/K microbatch averaging versus exact count-weighted global mean" width="100%"/>
</p>

<img src="assets/concept.svg" alt="How averaging a 3-token worker with a 1-token worker changes token weights" width="100%">

The short worker receives half the update for one token. Setting the two mean scales to **1.5 and 0.5** before averaging restores a quarter per token.

### A single change that triggers review

Modify the passing example in memory. The original file stays intact.

```python
import json
from pathlib import Path
from accummasscheck import analyze

path = Path("examples/clean.json")
payload = json.loads(path.read_text(encoding="utf-8"))
assert analyze(payload, path.parent)["ok"]
payload["updates"][0]["microbatches"][0]["scale"] = 0.5
report = analyze(payload, path.parent)
assert not report["ok"]
print(report["summary"])
```

Expected summary

```json
{
  "updates": 1,
  "bad_microbatches": 1
}
```

## Quick Start

Requires **Python 3.11+** only—implemented in a single pure-stdlib module ([`accummasscheck.py`](accummasscheck.py)).

```bash
# Install the `accummasscheck` CLI and module
python -m pip install .

# Check a balanced schedule (exit 0)
accummasscheck examples/clean.json

# Catch unequal per-unit weighting (exit 1)
accummasscheck examples/flagged.json

# Emit machine-readable JSON diagnostics for CI or scripts
accummasscheck examples/flagged.json --json
```

Or run directly without installing:

```bash
python accummasscheck.py examples/clean.json
python accummasscheck.py examples/flagged.json --json
```

<p align="center">
  <img src="assets/demo.svg" alt="rank_tail.json · AccumMassCheck terminal output and exit 1" width="100%"/>
</p>

## How the Math Works

For an optimizer update consisting of microbatches $i = 0, \dots, K-1$, each with valid unit count $n_i \ge 1$, reduction mode $r_i \in \{\text{mean}, \text{sum}\}$, and total applied scalar multiplier $s_i \ge 0$, let $N = \sum_{i} n_i$ be the total contributing units in the update.

Let $P$ be `worker_count`, or 1 when omitted. The multiplier $s_i$ is applied before averaging across workers.

$$w_i = \begin{cases} s_i / (P n_i) & \text{if } r_i = \text{mean} \\ s_i / P & \text{if } r_i = \text{sum} \end{cases}$$

For an **exact global mean** over all $N$ units, every unit must receive weight $1 / N$. AccumMassCheck evaluates three quantities per update:

| Metric | Formula | Exact Global Mean Target |
| :--- | :--- | :--- |
| **`ideal_scale`** | $P n_i / N$ (`mean`) or $P / N$ (`sum`) | The multiplier $s_i$ that yields exact $1/N$ unit weight |
| **`unit_gain`** | $w_i \cdot N$ | `1.0` (passes iff $\lvert \text{unit\_gain} - 1 \rvert \le \text{tolerance}$) |
| **`actual_mass`** | $\sum_i w_i \cdot n_i$ | `1.0` (necessary, **not** sufficient on its own!) |

> **Key insight**: In [`examples/flagged.json`](examples/flagged.json), `actual_mass` is `1.0`, yet `unit_gain` is `0.6667` for microbatch 0 and `2.0` for microbatch 1. Checking total mass alone misses unequal per-unit weighting completely.

## Integration Recipes

### 1. Python Library API

Use `analyze(data, base_dir)` directly inside training-loop preflight checks or custom tooling:

```python
import json
from pathlib import Path
from accummasscheck import analyze

path = Path("examples/clean.json")
report = analyze(json.loads(path.read_text(encoding="utf-8")), path.parent)

assert report["ok"], report["summary"]
print(report["summary"])
# {'updates': 1, 'bad_microbatches': 0}
```

### 2. Audit a PyTorch / LLM Variable-Length Accumulation Window

Record `(valid_units, reduction, applied_scale)` for each microbatch during a dry run or first step, then assert exact weighting before launching a multi-GPU run:

```python
from pathlib import Path
from accummasscheck import analyze

# Example: SFT accumulation window with sum-reduced CE loss normalized by total valid tokens
token_counts = [1840, 1210, 950]
total_tokens = sum(token_counts)

payload = {
    "tolerance": 1e-6,
    "updates": [
        {
            "id": "step-0",
            "microbatches": [
                {
                    "count": n_tokens,
                    "reduction": "sum",
                    "scale": 1.0 / total_tokens,
                }
                for n_tokens in token_counts
            ],
        }
    ],
}

report = analyze(payload, Path("."))
assert report["ok"], report["details"]
```

### 3. CI Regression Gate (`unittest` / `pytest` / Shell)

Gate schedule configs in CI using process exit codes:

```bash
# Fails the pipeline if any microbatch violates tolerance (exit 1)
# or if the schedule JSON is malformed (exit 2)
accummasscheck path/to/schedule.json --json > accum_report.json
```

## Input & Output Contract

### Input JSON Schema

Top-level value must be a strict JSON object (duplicate keys and `NaN` / `Infinity` constants are rejected). See [`examples/clean.json`](examples/clean.json) and [`examples/flagged.json`](examples/flagged.json).

| Field | Type | Required | Constraints & Meaning |
| :--- | :--- | :---: | :--- |
| `updates` | `list[object]` | Yes | Non-empty list of optimizer updates. |
| `tolerance` | `number` | No | Non-negative finite float; default `1e-6`. Relative error allowed around `unit_gain == 1.0`. |
| `updates[].id` | `string` | Yes | Non-empty unique identifier for the update. |
| `updates[].microbatches` | `list[object]` | Yes | Non-empty list of microbatches contributing to that update. |
| `updates[].worker_count` | `int` | No | 1 to 1,000,000 equally weighted workers. Each must have at least one microbatch. |
| `microbatches[].worker` | `int` | Conditional | Required exactly when `worker_count` is present. Use `0 <= worker < worker_count`. |
| `microbatches[].count` | `int` | Yes | Effective valid samples/tokens (`1 <= count <= 10^12`, booleans rejected). |
| `microbatches[].reduction` | `"mean" \| "sum"` | Yes | How the microbatch loss reduced its `count` units before scaling. |
| `microbatches[].scale` | `number` | Yes | Finite float `>= 0` representing all combined scalar multipliers applied to that microbatch loss. |

### Output JSON Schema (`schema_version: 1`)

Guaranteed strict RFC-compliant JSON (`allow_nan=False`). Complete golden outputs are committed in [`examples/clean.report.json`](examples/clean.report.json) and [`examples/flagged.report.json`](examples/flagged.report.json).

The following report comes from `examples/flagged.json`. Distributed updates also record `worker_units` in rank order and the `worker` on each microbatch.

```json
{
  "schema_version": 1,
  "ok": false,
  "summary": {
    "updates": 1,
    "bad_microbatches": 2
  },
  "details": {
    "updates": [
      {
        "id": "a",
        "units": 4,
        "actual_mass": 1.0,
        "bad_microbatches": 2,
        "microbatches": [
          {
            "microbatch": 0,
            "count": 3,
            "applied_scale": 0.5,
            "ideal_scale": 0.75,
            "unit_gain": 0.6666666666666666,
            "pass": false
          },
          {
            "microbatch": 1,
            "count": 1,
            "applied_scale": 0.5,
            "ideal_scale": 0.25,
            "unit_gain": 2.0,
            "pass": false
          }
        ]
      }
    ]
  }
}
```

### CLI Options & Exit Codes

```text
usage: accummasscheck [-h] [--version] [--json] input
```

| Exit Code | Meaning |
| :---: | :--- |
| **`0`** | Policy passed — every microbatch in every update is within `tolerance` of exact global-mean unit weight (`ok: true`). |
| **`1`** | Policy failed — valid input, but one or more microbatches have `abs(unit_gain - 1) > tolerance` (`ok: false`). |
| **`2`** | Input error — unreadable file, malformed/duplicate-key JSON, or schema/domain validation error (details printed to `stderr`). |

## Scope & Limits

- **Linear loss aggregation with equal per-unit target weights**: AccumMassCheck audits whether every contributing unit (sample or valid token) receives equal `1 / N` weight in the linear loss sum.
- **Explicit non-goals**: Does not inspect live model gradients, infer `DDP`/`FSDP` all-reduce scaling, compute padding masks from tensors, or track `AMP` `GradScaler` unscaling—supply the effective post-mask `count` and net scalar `scale` in your input payload.
- **Offline & deterministic**: Zero remote calls, zero telemetry, zero GPU or framework lock-in.

## Development & Verification

<img src="assets/badges.svg" alt="Python 3.11+, 0 runtime dependencies, v0.1.0, Ruff, 0BSD License" height="22"/>

The cross-platform GitHub Actions workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) verifies lint, formatting, wheel packaging, unit tests, and an out-of-tree CLI smoke check on **Linux, Windows, and macOS** across **Python 3.11 and 3.12**:

```bash
# Lint and format check
ruff check .
ruff format --check .

# Run full test suite
python -m unittest discover -s tests -v

# Build wheel & sdist, install, and verify installed CLI
python -m pip install build "ruff==0.17.8"
python -m build
python -m pip install dist/*.whl
python tools/check_release.py
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CHANGELOG.md`](CHANGELOG.md) for contribution guidelines and release notes.

## License

Released under the [Zero-Clause BSD (`0BSD`)](LICENSE) license—public-domain-equivalent freedom with no attribution requirement.
