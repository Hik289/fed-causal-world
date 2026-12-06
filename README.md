<div align="center">

<h1 align="center">FedCausalWorld</h1>

<h3 align="center">When Do Causal World Models Help Modular LLM Agents</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2610.00012"><img src="https://img.shields.io/badge/arXiv-2610.00012-b31b1b.svg" alt="arXiv:2610.00012"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11"></a>
</p>

<p align="center">
  <strong>Xinyuan Song · Zekun Cai</strong>
</p>

<p align="center">
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-benchmarks"><b>Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

> **TL;DR.** FedCausalWorld studies whether multiple private clients can
> compose a shared causal world model for tool-using LLM agents without
> centralizing local trajectories. Clients validate intervention-response
> structure locally; the server aggregates causal graph information, performs
> causal adjustment/rollout, and returns decentralized control signals for
> downstream agent planning.

<p align="center">
  <img src="figures/fig1_integrated_framework.png" width="92%" alt="FedCausalWorld integrated framework">
</p>
<p align="center">
  <sub><em>Figure 1. Local evidence supports interface validation, modular causal composition, and optional local control.</em></sub>
</p>

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | Can private clients compose a shared causal world model for tool-using agents without centralizing trajectories? |
| **Core method** | FedCausalWorld validates local intervention-response structure and aggregates causal graph information for decentralized control. |
| **Included artifacts** | Federated causal modules, tau-bench and ALFWorld experiments, baselines, and reproducibility notes. |
| **Fast validation** | `python src/fed_causal/pipeline.py` or `bash scripts/reproduce.sh` for CPU-only checks. |
| **Paper-scale reproduction** | tau-bench, ALFWorld, synthetic, and causal-control experiment scripts under `experiments/`. |

## 📖 Overview

Modern tool-using agents operate over modular worlds: account systems,
payment gateways, inventory modules, text environments, household simulators,
and other partially observed components. A purely sequential world model can
learn correlations in these traces, but those correlations often fail under
client heterogeneity, latent confounding, and distribution shift.

FedCausalWorld frames world-model sharing as **federated causal graph
composition**. Each client keeps its private interaction data local, estimates
candidate causal relations from interventions and responses, and shares only
validated interface structure. The server composes those structures into a
global causal world model used for planning, rollout, and prompt-level control.

This repository contains:

- A six-step **FedCausalCompose** pipeline for local module discovery,
  interface validation, causal graph composition, and decentralized control.
- Synthetic structural causal model (SCM) experiments for theory checks,
  including confounder shift, ICP validation, horizon scaling, and
  do-calculus non-identifiability.
- Agentic evaluation drivers for **tau-bench Retail**, **tau-bench Airline**,
  and **ALFWorld**.
- Multi-seed reproducibility scripts for studying variance in hosted LLM-agent
  benchmarks.

## 🧩 Method

FedCausalWorld separates graph aggregation from parameter averaging. Clients
estimate local causal modules and intervention-response edges; the server
aggregates stable interface structure rather than raw data or model weights.

<p align="center">
  <img src="figures/fig2_composition_control.png" width="92%" alt="Causal composition and optional local control">
</p>
<p align="center">
  <sub><em>Figure 2. Validated interfaces compose local mechanisms for downstream predictions; optional local control checks prerequisites, gates actions, and verifies residuals.</em></sub>
</p>

The core implementation in `src/fed_causal/pipeline.py` follows six steps:

1. **Local module identification**: define local state variables, actions, and
   incoming/outgoing interface events.
2. **Interface discovery**: propose cross-module edges from temporally matched
   outgoing and incoming events.
3. **Distributed intervention matching**: match `do(.)` events to downstream
   responses while tracking `N_min`, `q_hat`, `r_hat`, and verification
   probability.
4. **Cross-module edge validation**: retain edges that pass the
   intervention-response verification threshold.
5. **Causal composition**: compose a directed interface graph and perform
   topological causal rollout.
6. **Decentralized causal control**: emit module-level upstream/downstream
   constraints for agent planning.

## ✨ Empirical Takeaways

The repository is designed to test when causal world-model information helps
and when prescriptive control can be brittle. In tool environments with
explicit arguments, causal control can improve downstream decisions; in text
environments where causal state is implicit, the same control signal can be
less reliable.

## 📁 Repository Structure

```text
fedcausalworld/
├── README.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── figures/
│   ├── fig1_integrated_framework.png
│   ├── fig1_integrated_framework.pdf
│   ├── fig2_composition_control.png
│   └── fig2_composition_control.pdf
├── src/fed_causal/
│   ├── synthetic_scm_skeleton.py
│   ├── pipeline.py
│   ├── event_traces.py
│   ├── metrics.py
│   ├── llm_client.py
│   └── baselines/
├── experiments/
│   ├── anchor4_v5_icp.py
│   ├── anchor4_v9_b10fix.py
│   ├── anchor4_v10_horizon.py
│   ├── p11_taubench_3seed.py
│   ├── p12_alf_3seed_v2.py
│   ├── p13_b8e_icp.py
│   ├── p14_federated_3client.py
│   ├── p15_synthetic_3seed.py
│   ├── p22_docalculus_synthetic.py
│   └── p25_airline.py
└── scripts/
    └── reproduce.sh
```

## 💻 Installation

Create a fresh Python 3.11 environment:

```bash
conda create -n fedcausalworld python=3.11 -y
conda activate fedcausalworld
pip install -r requirements.txt
```

Optional benchmark packages:

```bash
pip install tau-bench
```

For ALFWorld, follow the [official setup](https://github.com/alfworld/alfworld)
and download the `valid_unseen` data.

The synthetic SCM experiments require only the dependencies in
`requirements.txt`; they do not call an LLM endpoint.

## 🔑 API Configuration

Agentic experiments use an OpenAI-compatible chat-completions endpoint.
Configure credentials in the environment:

```bash
export FED_CAUSAL_API_KEY="..."
export FED_CAUSAL_API_BASE_URL="https://your-endpoint.example/v1"
export FED_CAUSAL_MODEL="gpt-5.4-mini"
```

`OPENAI_API_KEY` and `OPENAI_BASE_URL` are accepted as fallbacks. Do not commit
real credentials. Pricing constants are used only for run-level cost estimates.

## 🚀 Quick Start

Run the CPU-only synthetic/theory checks:

```bash
bash scripts/reproduce.sh
```

This driver runs:

- synthetic SCM generation;
- confounder-shift verification;
- ICP edge-validation verification;
- horizon-scaling verification;
- three-seed synthetic reproducibility;
- Pearl-style do-calculus single-proxy check.

A lightweight pipeline smoke test is also available:

```bash
python src/fed_causal/pipeline.py
```

## 📊 Benchmarks

### tau-bench Retail

```bash
python experiments/p11_taubench_3seed.py \
  --baselines B2_GlobalSeqWM B7d_AnnotatedNoFraming_NoInt \
              B8d_AnnotatedNoFraming B9_AnnotatedNoFramingNoControl \
              B10_OracleCausalWM \
  --seeds 0 1 2 \
  --log_dir runs/p11_taubench_retail
```

### tau-bench Airline

```bash
python experiments/p25_airline.py \
  --baselines B2_GlobalSeqWM B7d_AnnotatedNoFraming_NoInt \
              B8d_AnnotatedNoFraming B9_AnnotatedNoFramingNoControl \
              B10_OracleCausalWM \
  --log_dir runs/p25_airline
```

### ALFWorld

```bash
python experiments/p12_alf_3seed_v2.py \
  --baselines B8d_AnnotatedNoFraming \
  --n_tasks 50 \
  --seed 0 \
  --log_dir runs/p12_alfworld
```

## 🆚 Baselines

| ID | Description |
| :-- | :-- |
| `B2_GlobalSeqWM` | Global sequential world model without explicit causal structure. |
| `B7d_AnnotatedNoFraming_NoInt` | Annotated dependency model without intervention validation. |
| `B8d_AnnotatedNoFraming` / `B8_FedCausalCompose` | Full causal world-model framing with validated dependencies. |
| `B9_AnnotatedNoFramingNoControl` | Causal dependency information without the control clause. |
| `B10_OracleCausalWM` | Oracle causal graph upper-bound baseline. |
| `B11_CentralizedSeq` | Centralized full-sequence upper-bound baseline in the core library. |

## 📤 Outputs

Experiment scripts write task-level and aggregate artifacts under the selected
`--log_dir`:

```text
<baseline>_predictions.jsonl
summary.json
```

Typical metrics include task success, transition exact match, module/event
match rates, Wilson or bootstrap confidence intervals, token usage, and
estimated cost.

## 📋 Experiment Notes

Hosted LLM endpoints and simulator agents may be non-deterministic even when
temperature is fixed. For agentic experiments, report multiple seeds and keep
task-level traces for error analysis. Synthetic SCM experiments are
deterministic once the random seed is fixed.

This repository does not redistribute tau-bench or ALFWorld data. Please
install those benchmarks from their official sources.

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{song2026causalworldmodels,
  title         = {When Do Causal World Models Help Modular {LLM} Agents},
  author        = {Xinyuan Song and Zekun Cai},
  year          = {2026},
  eprint        = {2610.00012},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2610.00012},
  url           = {https://arxiv.org/abs/2610.00012}
}
```

## 📜 License

This project is released under the MIT License. See [LICENSE](LICENSE).
