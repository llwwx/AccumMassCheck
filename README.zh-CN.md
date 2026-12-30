<div align="center">

<img src="assets/banner.zh-CN.svg" alt="AccumMassCheck · 两个进程分别贡献 3 个和 1 个词元时的权重变化" width="100%"/>

**核算不同微批次或进程的有效词元数不一致时，每个词元实际贡献的权重。**

[English](README.md) · **简体中文**

[为什么需要 AccumMassCheck？](#为什么需要-accummasscheck) · [快速上手](#快速上手) · [数学原理](#数学原理) · [接入示例](#接入示例) · [输入与输出规范](#输入与输出规范) · [适用范围与边界](#适用范围与边界)

<img src="assets/badges.zh-CN.svg" alt="Python 3.11+, 零运行时依赖, v0.1.0, Ruff, 0BSD 许可证" height="22"/>

</div>

损失的总权重恰好为 **1.0**，仍可能有一个词元被算了两次。训练前先核对每个词元的实际权重，避免整轮训练都沿用有偏的更新。

## 一分钟上手 · 两个进程的有效词元数不同

两个进程分别有 3 个和 1 个有效词元，都按本地均值反传且 `scale: 1`。进程间求平均后，最后一个词元的权重达到全局均值目标的两倍。

在仓库根目录使用 Python 3.11+，无需安装。

```bash
python accummasscheck.py examples/rank_tail.json --json
```

[完整输入](examples/rank_tail.json) · [完整报告](examples/rank_tail.report.json) · 退出码 `1` · `details.updates[0].microbatches[1]`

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

按进程等权平均时，在更新记录中设置 `worker_count`，为每个微批次填写从 0 开始的 `worker` 和**进程间平均前**的系数。每个进程都须贡献样本，`worker_units` 按进程编号排列。本例的均值系数应改为 **1.5 和 0.5**。求和时用 `worker_count / 总有效单元数`。同时省略两字段即可按原单流方式计算。进程缺席或自定义通信钩子需另行建模。

## 为什么需要 AccumMassCheck？

梯度累积看起来很简单——把每个 microbatch 的均值损失除以累积步数 `K` 再 `.backward()`。但只要不同 microbatch 里的**有效样本数或有效 Token 数不一致**，朴素的 `loss.mean() / K` 就会悄无声息地扭曲优化目标：

- **变长序列与 LLM / SFT 掩码**：由于 padding 或 prompt mask，microbatch 0 可能有 `1,800` 个有效 loss token，而 microbatch 1 只有 `450` 个。如果两边都直接乘 `0.5`，短批次里每个 token 的梯度权重就会是长批次的 **4 倍**。
- **Epoch 末尾残余尾批（Tail Batch）**：一个含 `3` 个样本的正常 microbatch 搭配一个仅含 `1` 个样本的尾批，两边各乘 `0.5` 时，虽然总缩放权重 `actual_mass` 恰好等于 `1.0`，但尾批样本实际拿到了 **`2.0×` 理想权重**（相对前批样本放大了 **3 倍**）。
- **提前截断 / 除数错配**：累积窗口在未满 `K` 步时提前 `optimizer.step()`（例如只累积了 3 步却仍除以 `4`），导致 `actual_mass = 0.75`，边界步的等效学习率被无声缩小。
- **混用 `mean` 与 `sum` 归约**：在同一更新窗口内混用 `mean` 和 `sum` 损失归约时，稍有不慎就会产生缩放漂移，而常规的“检查 loss 非 NaN”测试根本无法察觉。

**AccumMassCheck** 提供纯本地、确定性的离线审计：只需提供各 microbatch 的有效单位数 `count`、归约方式（`mean` 或 `sum`）及合并缩放系数 `scale`，即可算出**理想缩放比例**、**单样本/单 Token 相对增益**与**有效总质量**——**纯 Python 3.11+ 标准库，无需 GPU、API Key 或网络连接**。

<p align="center">
  <img src="assets/bias-diagram.svg" alt="两批分别含 3 个和 1 个样本。等比例缩放使尾批样本权重翻倍，按样本数缩放后每个样本权重均为四分之一。" width="100%"/>
</p>

<p align="center">
  <img src="assets/concept.zh-CN.svg" alt="两个进程分别贡献 3 个和 1 个词元时的权重变化" width="100%"/>

短批次的一个词元拿走了一半权重。将两个进程的均值系数分别设为 **1.5 和 0.5**，平均后每个词元恰好占四分之一。
</p>

### 只改一处，验证判定边界

在内存中修改通过检查的样例，观察判定如何改变。原文件保持不变。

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

预期摘要

```json
{
  "updates": 1,
  "bad_microbatches": 1
}
```

## 快速上手

仅依赖 **Python 3.11+**，核心实现位于单文件 [`accummasscheck.py`](accummasscheck.py)，无任何第三方运行时依赖。

```bash
# 安装 `accummasscheck` 命令行工具与模块
python -m pip install .

# 检查权重均衡的配置（退出码 0）
accummasscheck examples/clean.json

# 揪出不等权 microbatch 偏差（退出码 1）
accummasscheck examples/flagged.json

# 输出机器可读的完整 JSON 诊断报告（适合 CI 与脚本自动化）
accummasscheck examples/flagged.json --json
```

也可以不安装直接运行：

```bash
python accummasscheck.py examples/clean.json
python accummasscheck.py examples/flagged.json --json
```

<p align="center">
  <img src="assets/demo.zh-CN.svg" alt="rank_tail.json 的终端结果及退出码 1" width="100%"/>
</p>

## 数学原理

设一次参数更新包含 $K$ 个 microbatch（$i = 0, \dots, K-1$），第 $i$ 个 microbatch 含有效样本/Token 数 $n_i \ge 1$、归约方式 $r_i \in \{\text{mean}, \text{sum}\}$、合并后的总标量乘子为 $s_i \ge 0$，总有效单位数为 $N = \sum_i n_i$。

令 $P$ 为 `worker_count`，未指定时取 1。$s_i$ 在进程间平均前施加，每个有效单位的实际权重如下。

$$w_i = \begin{cases} s_i / (P n_i) & r_i = \text{mean} \\ s_i / P & r_i = \text{sum} \end{cases}$$

若要等价于对全部 $N$ 个单位取**精确全局平均**，每个单位的权重必须严格为 $1 / N$。AccumMassCheck 会为每次更新核验以下三个指标：

| 指标 | 计算公式 | 精确全局平均目标值 |
| :--- | :--- | :--- |
| **`ideal_scale`** | $P n_i / N$（`mean`）或 $P / N$（`sum`） | 让每个单位权重恰好为 $1/N$ 时应采用的乘子 $s_i$ |
| **`unit_gain`** | $w_i \cdot N$ | `1.0`（当且仅当 $\lvert \text{unit\_gain} - 1 \rvert \le \text{tolerance}$ 时通过） |
| **`actual_mass`** | $\sum_i w_i \cdot n_i$ | `1.0`（必要条件，但**绝非充分条件**） |

> **关键提示**：在 [`examples/flagged.json`](examples/flagged.json) 中，总权重 `actual_mass` 恰好是 `1.0`，但第 0 个 microbatch 的 `unit_gain` 为 `0.6667`，第 1 个却高达 `2.0`。仅检查总缩放和会完全漏掉这种权重倾斜。

## 接入示例

### 1. Python 库调用

在训练启动前自检或配置校验脚本中直接调用 `analyze(data, base_dir)`：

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

### 2. 校验 PyTorch / LLM 变长序列梯度累积窗口

在正式开训前的 dry-run 或首个累积窗口中记录每个 microbatch 的 `(有效 token 数, reduction, 实际缩放系数)` 并校验：

```python
from pathlib import Path
from accummasscheck import analyze

# 示例：SFT 场景下用 sum 归约交叉熵，并按整个累积窗口的有效 token 总数归一化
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

### 3. CI 自动化门禁

直接利用 CLI 退出码把权重检查接入 CI 流水线：

```bash
# 若存在超出容差的 microbatch（退出码 1）或输入格式有误（退出码 2），自动阻断流水线
accummasscheck path/to/schedule.json --json > accum_report.json
```

## 输入与输出规范

### 输入 JSON 字段说明

顶层必须为严格 JSON 对象（自动拒绝重复键与 `NaN` / `Infinity` 非常规常量）。完整样例见 [`examples/clean.json`](examples/clean.json) 与 [`examples/flagged.json`](examples/flagged.json)。

| 字段 | 类型 | 必填 | 约束与含义 |
| :--- | :--- | :---: | :--- |
| `updates` | `list[object]` | 是 | 非空参数更新列表。 |
| `tolerance` | `number` | 否 | 非负有限浮点数，默认 `1e-6`，表示 `unit_gain` 相对 `1.0` 允许的最大绝对偏差。 |
| `updates[].id` | `string` | 是 | 非空且唯一的更新标识。 |
| `updates[].microbatches` | `list[object]` | 是 | 非空 microbatch 列表。 |
| `updates[].worker_count` | `int` | 否 | 1 至 1,000,000 个等权进程，每个进程至少提交一个微批次。 |
| `microbatches[].worker` | `int` | 按条件 | 仅在声明 `worker_count` 时必填，取值满足 `0 <= worker < worker_count`。 |
| `microbatches[].count` | `int` | 是 | 有效样本或有效 Token 数量（`1 <= count <= 10^12`，拒绝布尔值）。 |
| `microbatches[].reduction` | `"mean" \| "sum"` | 是 | 该 microbatch 损失在乘以 `scale` 前的归约方式。 |
| `microbatches[].scale` | `number` | 是 | `>= 0` 的有限浮点数，表示作用于该 microbatch 损失的全部标量乘子之积。 |

### 输出 JSON 结构（`schema_version: 1`）

严格遵循 RFC JSON 规范（`allow_nan=False`），完整标准输出见 [`examples/clean.report.json`](examples/clean.report.json) 与 [`examples/flagged.report.json`](examples/flagged.report.json)。

以下是 `examples/flagged.json` 的完整输出。多进程更新还会按进程编号列出 `worker_units`，并在各微批次记录 `worker`。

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

### CLI 参数与退出码

```text
usage: accummasscheck [-h] [--version] [--json] input
```

| 退出码 | 含义 |
| :---: | :--- |
| **`0`** | 检查通过——所有更新中的每个 microbatch 均满足容差要求（`ok: true`）。 |
| **`1`** | 发现偏差——输入合法，但至少一个微批次满足 `abs(unit_gain - 1) > tolerance`（`ok: false`）。 |
| **`2`** | 输入错误——文件无法读取、JSON 存在重复键或非常规常量、或字段校验失败（错误详情输出到 `stderr`）。 |

## 适用范围与边界

- **仅覆盖等权线性损失聚合**：用于核验每个有效单位（样本或 Token）在线性损失累加中是否严格获得 `1 / N` 的全局平均权重。
- **明确不覆盖的范围**：不推断模型内部梯度、不自动感知 `DDP`/`FSDP` 多卡归约倍率、不从张量直接计算 padding mask，也不追踪 `AMP` `GradScaler` 反缩放状态——请在输入中提供经 mask 过滤后的有效 `count` 与净标量乘子 `scale`。
- **纯离线、确定性**：零外部网络请求、零框架绑定，开箱即用。

## 本地开发与验证

跨平台 GitHub Actions 工作流（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）会在 **Linux、Windows、macOS** 与 **Python 3.11 / 3.12** 上完整执行代码检查、格式化校验、打包安装与独立 CLI 验证：

```bash
# 代码规范与格式检查
ruff check .
ruff format --check .

# 运行完整测试套件
python -m unittest discover -s tests -v

# 构建 wheel/sdist、安装并执行发布后 CLI 冒烟验证
python -m pip install build "ruff==0.17.8"
python -m build
python -m pip install dist/*.whl
python tools/check_release.py
```

贡献指南与变更记录详见 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与 [`CHANGELOG.md`](CHANGELOG.md)。

## 开源许可

本项目采用 [Zero-Clause BSD (`0BSD`)](LICENSE) 许可证发布——等同于公有领域的极简宽松授权，可自由使用、修改与分发，甚至无需保留署名。
