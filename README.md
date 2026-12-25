# AccumMassCheck

**Find unequal microbatch reduction bias before training.**

![Actual fixture results](assets/demo.svg)

[中文说明](README.zh-CN.md) · [Input examples](examples/) · [Tests](tests/) · [License](LICENSE)

## Why

Sample-level mean objectives require weights proportional to contributing sample/token counts. Compare actual scalar multipliers for microbatch mean or sum losses to the exact global mean. Report effective total mass and per-unit relative gain.

## Quick start

Python 3.11+, no runtime dependencies, GPU, API keys, or network calls.

```bash
python -m pip install .
accummasscheck examples/clean.json
accummasscheck examples/flagged.json --json
```

Or run without installing: `python accummasscheck.py examples/clean.json`.

## Input contract

updates: unique id and microbatches containing count (effective valid units), reduction=mean/sum, scale>=0 (all scalar multipliers combined). tolerance relative to ideal unit weight. See [clean](examples/clean.json) and [flagged](examples/flagged.json).
The analysis API returns a JSON-serializable report with `schema_version`, `ok`, `summary`, and `details`.

```python
import json
from pathlib import Path
from accummasscheck import analyze

path = Path("examples/clean.json")
result = analyze(json.loads(path.read_text(encoding="utf-8")), path.parent)
print(result["summary"])
```

## Real outputs (synthetic inputs)

### Clean fixture

```text
updates: 1
bad_microbatches: 0
exit: 0
```
### Flagged fixture

```text
updates: 1
bad_microbatches: 2
exit: 1
```


Exit codes: **0** means policy passed, **1** means valid input flagged a policy failure, **2** means invalid input.
Use `--json` for automation; reports are also committed in `examples/`.

## Limits

Only linear loss aggregation with equal unit weights. Does not infer model gradients, DDP scaling, padding masks, or AMP unscaling.

## Development

```bash
python -m unittest discover -s tests -v
python -m pip install build
python -m build
```

The workflow tests Linux, Windows, and macOS after installing a built wheel. See [CONTRIBUTING](CONTRIBUTING.md).
No remote services or physical devices are required. Licensed 0BSD.
