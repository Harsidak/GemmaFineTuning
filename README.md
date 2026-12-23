<div align="center">

# GemmaFineTuning

**Fine-tune Gemma 4 into a coding agent, end to end.**

[![Kaggle Bronze](https://img.shields.io/badge/Kaggle-Bronze%20·%20Top%209.4%25-CD7F32?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![Gemma 4](https://img.shields.io/badge/model-Gemma%204-4285F4?logo=google&logoColor=white)](https://ai.google.dev/gemma)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

Bronze medal (top 9.4%, 671st of 7,142) in Kaggle's [Gemma 4 Developer Agent competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview).<br>
A pipeline to fine-tune Gemma 4 with LoRA on agent trajectories, evaluate it SWE-bench style,<br>
and package a declarative ADK submission. Includes swe-kit, a code locator with 70% top-3 file hit.

[Quick start](#-quick-start) · [Full guide](docs/GUIDE.md) · [Experiments](experiments/tracker.md)

</div>

---

## ✨ Highlights

<table>
<tr>
<td width="33%" valign="top">

### 🥉 Bronze medal
**671st of 7,142** teams in the Gemma 4 Developer Agent competition.<br>
Submission archived in [`ctrl_022`](experiments/arms/ctrl_022/arm.yaml).

</td>
<td width="33%" valign="top">

### 🔁 End-to-end LoRA
One command takes trajectories to a validated `submission.zip`: train, export, package, eval, report. Runs on GPU and TPU.

</td>
<td width="33%" valign="top">

### 🔎 swe-kit
Puts the file to fix in its top 3 on **70%** of 30 held-out tasks, vs 43% for `git grep`.
[EXP-016](experiments/exp_016_skill_first_agent/notes.md)

</td>
</tr>
</table>

## ⚙️ How it works

You give it **agent trajectories**: JSONL runs of an agent fixing bugs with the competition's 9 tools.

```mermaid
flowchart LR
    A[setup] --> B[preflight] --> C[train] --> D[export] --> E[package] --> F[eval] --> G[report]
```

| Phase | What happens |
| :--- | :--- |
| **preflight** | Checks the data contract and blocks benchmark leakage |
| **train** | LoRA / QLoRA with resume, OOM fallbacks and best-checkpoint selection |
| **export → package** | Served-model-ready `.safetensors` → validated `submission.zip` |
| **eval → report** | Smoke eval with the official harness → `REPORT.md` with curves and next steps |

Each phase runs in its own subprocess under a hard deadline, so a crash in one phase never costs you the zip.

## 🚀 Quick start

```bash
uv sync
uv run python -m pytest        # ~3 min on CPU: the whole pipeline on a tiny Gemma-4

# data/train_trajectories.jsonl is a one-record sample; swap in your own files
uv run python pipeline/main.py --action validate-data --preset local_single_gpu --train-data data/train_trajectories.jsonl
uv run python pipeline/main.py --action train         --preset local_single_gpu --train-data data/train_trajectories.jsonl
```

Results land in `runs/<date>_<name>/`. On Kaggle, run `kaggle/multi_lora_sft.ipynb` or push it from your machine:

```bash
uv run scripts/kaggle_push.py -multi_lora_sft --hours 11   # 31B on 4x L4
uv run scripts/kaggle_push.py -tpu --hours 2               # E4B on TPU v5e-8
```

### Presets

| `--preset` | Model / method | Hardware |
| :--- | :--- | :--- |
| `31b_4x_l4` *(default)* | 31B NF4 QLoRA, FSDP | Kaggle 4x L4 |
| `e4b_4x_l4` | E4B bf16 LoRA, DDP | Kaggle 4x L4 |
| `e4b_tpu` | E4B bf16 LoRA, Tunix (JAX) | Kaggle TPU v5e-8 |
| `local_single_gpu` | E4B NF4 QLoRA | one GPU, ≥ 16 GiB |

> [!TIP]
> Data format, run outputs, config keys and troubleshooting are all in **[`docs/GUIDE.md`](docs/GUIDE.md)**.

## 📁 Repo layout

```
pipeline/               CLI (main.py) + orchestrated training pipeline (multi_lora_sft/)
tpu_training/           JAX / Tunix trainer for TPU
data/Skills/swe-kit/    code locator + agent skill scripts
kaggle/                 launcher notebooks (archive/ = early ones)
experiments/            one folder per experiment, tracker.md is the index
docs/GUIDE.md           full reference
```

## 📝 Citation

```bibtex
@misc{harsidak_singh_2026,
  title     = {GemmaFineTuning},
  url       = {https://www.kaggle.com/dsv/21381276},
  DOI       = {10.34740/KAGGLE/DSV/21381276},
  publisher = {Kaggle},
  author    = {Harsidak Singh},
  year      = {2026}
}
```

<div align="center"><sub>Apache 2.0 · Built for the Kaggle Gemma 4 Developer Agent competition</sub></div>
