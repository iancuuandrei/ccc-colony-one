<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-header-dark.svg">
  <img src="docs/assets/readme-header-light.svg" width="440" height="108" alt="Colony: One">
</picture>

**Policy/Value Residual Network + Exact In-Graph Tactics for Cloudflight Coding Contest 2026 (Level 4)**

*1st in Cluj · 7th Worldwide — going from a hand-built heuristic to a 12-generation self-play ONNX evaluator in one afternoon.*

[![Standing: 1st Cluj / 7th Global](https://img.shields.io/badge/CCC%202026-1st%20Cluj%20%C2%B7%207th%20Worldwide-2ea44f)](#lineage-and-results)
[![PyTorch](https://img.shields.io/badge/PyTorch-Self--Play%20RL-EE4C2C?logo=pytorch&logoColor=white)](train.py)
[![ONNX <= 5 MiB](https://img.shields.io/badge/ONNX-%E2%89%A45%20MiB%20Contract-005CED?logo=onnx&logoColor=white)](check_onnx.py)
[![Final Model: gen12](https://img.shields.io/badge/Final%20Upload-gen12%20(69%25%20vs%20gen09)-0969da)](release/gen12/model.onnx)

<p>
  <a href="#the-problem"><strong>The Problem</strong></a> &nbsp;&middot;&nbsp;
  <a href="#pipeline--network"><strong>Pipeline</strong></a> &nbsp;&middot;&nbsp;
  <a href="#lineage-and-results"><strong>Results</strong></a> &nbsp;&middot;&nbsp;
  <a href="#research--exact-tactics"><strong>Research &amp; Proofs</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Reproduce</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/PROVENANCE.md"><strong>Provenance</strong></a>
</p>

<table>
  <tr>
    <td align="center"><a href="https://github.com/iancuuandrei"><img src="https://github.com/iancuuandrei.png" width="44" alt="iancuuandrei"><br><sub><b>@iancuuandrei</b></sub></a></td>
    <td align="center"><a href="https://github.com/TApop26"><img src="https://github.com/TApop26.png" width="44" alt="TApop26"><br><sub><b>@TApop26</b></sub></a></td>
    <td align="center"><a href="https://github.com/MirceaGodiac"><img src="https://github.com/MirceaGodiac.png" width="44" alt="MirceaGodiac"><br><sub><b>@MirceaGodiac</b></sub></a></td>
  </tr>
</table>

</div>

---

## Overview

This repository holds our complete entry for **Level 4 of the Cloudflight Coding Contest "Colony: One"** (23 October 2026) — a live Glicko-2 tournament where every team submits **one ONNX file** and the organizers' **fixed PUCT tree search** (100 simulations per action) plays it against everyone else.

Because we could not touch the search, every Elo gain had to come from making the evaluator sharper, calibrating its logits and values to a shallow 100-sim search, and baking **engine-verified exact tactical rules** straight into the exported ONNX graph.

- **Starting point (`h1`):** a hand-built heuristic evaluator that beat the Level 3 baseline **66%** of the time.
- **First neural jump (`gen01`):** won **388 / 400 (97.0%)** against our strongest exact-tactics heuristic (`tactical-v2`).
- **Final upload (`gen12`):** [`release/gen12/model.onnx`](release/gen12/model.onnx) (SHA-256 `540cc1b0403fbc10f5b90a4d71a377c3bd7048084a01ff5a84229eaaa591c1ed`), beating the previous live incumbent `gen09` **69.25%** across 400 paired games.

This README explains the game constraints, the self-play and ONNX pipeline, every research idea we tested (including what **failed**), and the honest limitations we observed on real tournament opponents. Detailed mid-contest provenance notes live in [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

---

## The Problem

- **The game:** An 8×8 board with six piece types per side (*Ping, Daemon, Exploit, Trace, Ice, Kernel*) and **two actions per turn**. Capturing an unguarded enemy Kernel wins. Pieces adjacent to their own Kernel act as **bodyguards** (an attack on a guarded Kernel kills one guard instead). A shrinking **firewall** locks the outer ring after rounds 8, 16, 24, and 26, destroying anything on it, and a bare-Kernels rule settles Kernel-only endgames.
- **The contract:** One ONNX graph mapping `(batch, 16, 8, 8)` to **4,096 move logits** and a side-to-move **value in `[-1, 1]`**, under hard limits: **≤ 5 MiB**, allow-listed ONNX operators with constant shapes/indices, **≤ 2 s** upload validation, and **≤ 15 s** CPU per match.
- **The fixed referee search:** 100 PUCT simulations (`c_puct = 1.5`, batch 8 with virtual loss, Dirichlet noise, temperature sampling for the first 8 actions). **We cannot change the search — only the evaluator.**

---

## Pipeline & Network

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
    <img src="docs/assets/pipeline-light.svg" alt="Colony: One distributed self-play, GPU learner with in-graph exact tactical rules, and paired arena gate pipeline" width="100%">
  </picture>
</p>

### Network Anatomy ([`net.py`](net.py))

- **33 exact in-graph feature planes:** 16 raw input channels + 17 computed with fixed shift matrices encoding exact piece attack geometry (blocked rays, Daemon adjacent shooting & range 2–3 capture, Trace minimum range 2).
- **SE-ResNet trunk:** `48ch × 5` blocks (`gen01`–`gen07`), then function-preserving **Net2Net widening** ([`widen.py`](widen.py)) to `80ch × 6` from `big80x6_a` onward.
- **Bilinear `from × to` policy head + auxiliary value heads:** Outputs all 4,096 move logits; training-only side heads (root-Q and remaining game length) are stripped at ONNX export for zero inference overhead.
- **Exact tactical composition:** In-graph **R1 + R2 forced-win override** (`value = 0.99`, `+30` policy bonus whenever a provably forced capture exists this turn), an **exhaustively proved bare-Kernel endgame solver**, and a final `[-1, 1]` `Clip` ([`final_clip.py`](final_clip.py)).

---

## Lineage and Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lineage-and-diagnostics-dark.svg">
    <img src="docs/assets/lineage-and-diagnostics-light.svg" alt="Paired arena gate win rates from gen01 to gen12 and live tournament value MSE by game phase" width="100%">
  </picture>
</p>

Every arena result uses **paired games** under the exact referee MCTS (100 sims, Level 4 scene, each seed played as both Cyan and Magenta; raw summaries in [`analysis/gate_summary.json`](analysis/gate_summary.json)):

| Generation | Key Change | Paired Arena Result |
| :--- | :--- | :--- |
| `h1` | Hand-built evaluator covering all six pieces | **66.0%** vs Level-3 model |
| `tactical-v2` | `h1` + exact two-action certificates | **70.7%** vs `h1` |
| **`gen01`** | First CNN trained on 12k `h1` games | **388 / 400 (97.0%)** vs `tactical-v2` |
| `gen02 → gen07` | Expert iteration, hard restarts, site Reanalyse, overrides | **77.5% · 74.0% · 59.75% · 70.0% · 74.25% · 60.25%** (each vs predecessor) |
| `big80x6_a` | Net2Net function-preserving widening `gen07 → 80×6` | **56.0%** vs `gen07` |
| `gen09` | Continued `80×6` self-play lineage | **75.25%** vs `big80x6_a` |
| `gen10` / `gen11` | Continued training (`gen11` rejected below 52% gate) | **52.25%** vs `gen09` / 51.5% vs `gen10` *(not promoted)* |
| **`gen12` *(final upload)*** | Fresh self-play window on `80×6` | **62.75%** vs `gen10` · **69.25%** vs `gen09` |
| `E2` / `E5` *(RunPod)* | `80×6`, long runs (12k + 10k steps) on all 1.6M positions | `E2` **77.8%** vs `gen07`; `E5` **56.8%** vs `E2` (**82%** vs `gen07`) |

All released models in [`release/`](release/) carry SHA-256 pins in [`sync_allowlist.json`](sync_allowlist.json); checkpoints for `gen09`, `gen12`, and `big80x6_a` live in [`checkpoints/`](checkpoints/).

### Live Tournament Diagnostics (28 Real Games)

Replaying the last **28 complete live tournament games** ([`analysis/site_eval.py`](analysis/site_eval.py) → [`analysis/site_history_eval.json`](analysis/site_history_eval.json)) gave **14/28 wins** (8/14 Cyan, 6/14 Magenta; 1/7 against the strongest opponent), with losses averaging **58 actions** vs **39** for wins:

| Model | Rounds 1–8 MSE | Rounds 9–16 MSE | Rounds 17+ MSE | Observation |
| :--- | :---: | :---: | :---: | :--- |
| `gen07` | 0.82 | 0.35 | 0.78 | Balanced baseline |
| `gen09` | 0.76 | 0.40 | 0.95 | Stronger opening, mild late drift |
| `gen10` | 0.77 | 0.38 | 1.33 | Late-game error rising |
| **`gen12`** | **0.74** | **0.33** | 1.40 | Best opening/midgame, worst Round 17+ error |
| `E5` | 0.76 | 0.34 | **0.71** | Best late-game calibration, yet underperformed live |

**Key takeaway:** Holdout loss dropped monotonically across every generation (no classic overfitting), yet **later self-play models drifted on Round 17+ endgames** because self-play only reached Round 17+ ~2% of the time whereas real tournament losses happened there. Phase-weighted sampling (`×3` for rounds 9–16, `×6` for 17+) and late-game restarts are implemented (`--late-weight`), though `gen13` did not finish before the contest closed.

---

## Research & Exact Tactics

Every idea from our 106-source research dossier ([`research_inputs/`](research_inputs/)) and literature reviews ([`analysis/research.md`](analysis/research.md)) was kept or rejected strictly by **400-game paired arena measurement**:

### Learning Loop, Data Efficiency & Architecture

| Idea | Source | How We Used It | Measured Verdict |
| :--- | :--- | :--- | :--- |
| **AlphaZero / Expert Iteration** | [arXiv:1705.08439](https://arxiv.org/abs/1705.08439), Silver et al. 2018 | Self-play under the exact referee MCTS, distill visits, gate, repeat | **Kept** — drove `gen01 → gen12` |
| **Playout-Cap Randomization** | KataGo ([arXiv:1902.10565](https://arxiv.org/abs/1902.10565)) | 30–35% of moves searched at 250–400 sims (policy+value); rest at 100 sims (value only) | **Kept** |
| **Auxiliary Heads** | KataGo | Training-only root-Q & remaining-length heads (stripped at export) | **Kept** |
| **Soft-Z Value Targets** | Willemsen et al. 2021; [arXiv:2609.09094](https://arxiv.org/abs/2609.09094) | Target `0.8·z + 0.2·root-Q` (`0.5/0.5 → 44.5%`; pure `z → 53.75%` vs `60.25%` main) | **Kept (0.8 / 0.2)** |
| **Hard-State Restarts & Uncertainty** | Go-Exploit ([2302.12359](https://arxiv.org/abs/2302.12359)), RGSC ([2602.20809](https://arxiv.org/abs/2602.20809)), NeurIPS 2025 | 20–35% games restart from high `|z − Q|`, uncertain (`|q| < 0.2`), & real site states | **Kept** (`gen05` 70%, `gen06` 74.25%; correlational) |
| **Reanalyse + Opponent Pool** | [arXiv:2104.06294](https://arxiv.org/abs/2104.06294); Wang et al. 2023 | 800-sim re-search on real site games; 20% games vs older models | **Kept** |
| **8× Dihedral Symmetry** | Metamorphic testing (2023) | Verified 0 mismatches across 11,112 legal-move checks | **Kept** |
| **Net2Net Widening** | [arXiv:1511.05641](https://arxiv.org/abs/1511.05641) | `widen.py`: `gen07 (48×5) → 80×6` preserved to `6e-6`, then fine-tuned | **Kept** (**56.0%** vs `gen07`) |
| **52% Gate + Warm Starts** | [arXiv:2609.37447](https://arxiv.org/abs/2609.37447) | Lowered from 55% so real +10–30 Elo steps weren't discarded by noise | **Kept** |
| **Gumbel Completed-Q Targets** | Danihelka et al., ICLR 2022 | Offline study (`evolve_targets/`): 50/50 mix cut regret **31–34%** at zero search cost | **Implemented** (`--policy-mix`); A/B unfinished |
| **Hybrid Attention Net** | Chessformer ([arXiv:2605.19091](https://arxiv.org/abs/2605.19091)) | `arch_attn/` with learned `(dr, dc)` bias: **59.5%** vs equal CNN at 1.6× latency | **Promising**; trailed warm-started CNN lineage |
| **Opponent-Policy Aux + Surprise Weighting** | KataGo methods notes | A/B on identical data window (`60.25%` vs `70.0%` plain main) | **Rejected** |

### Engine-Verified Exact Tactical Certificates

Rather than hoping a shallow 100-sim search never blunders a forced mate, we used an **LLM-propose / brute-force-verify** loop (in the spirit of AlphaEvolve and ReEvo) to discover exact tactical rules and compile them into fixed ONNX matrix operations. Every rule passed brute-force engine verification with **zero violations**:

| Certificate | Rule | Brute-Force Verification | Shipped in `gen12`? |
| :--- | :--- | :--- | :---: |
| **R1** | Legal attack on enemy Kernel with `guards < actions_left` wins this turn | **0 violations** / 203,193 positions | Yes |
| **R2** | With 2 actions left, piece relocates then captures unguarded Kernel | **0 violations**; `R1 ∪ R2` catches **2,041 / 2,044** forced kills in ONNX | Yes |
| **Bare-Kernel Endgame** (`codex/endgame/`) | Exhaustive solver when only two Kernels remain | **44,352 states**, 283,648 actions, **0 mismatches** | Yes |
| **Three-Piece Endgame** (`threepiece/`) | Forced win for Kernel vs lone Kernel + one piece | **344,000** positive states, **559,600** actions audited | Verified, unshipped |
| **Forced Loss** (`evolve_loss/`) | Mover cannot avoid losing by end of opponent's next turn | **0 violations**, **100%** of 5,745 losses in 250k holdout | Verified, unshipped |
| **Firewall Trap** (`evolve_firewall/`) | Burning ring cannot be escaped in time (exact Cyan/Magenta timing) | **0 violations** / 126,453 positions (**99.4%** coverage) | Verified, unshipped |

<details>
<summary>Calibration loopholes &amp; rejected directions we tested and dropped</summary>

- **Post-hoc logit/value calibration (200 paired games vs `gen04`):** `logits / 1.4` → 53%, opening sharpening `×3` → 52.5%, opening sharpening `×8` → 41%, `value × 0.6` → 38%. The trained model was already well matched to the referee search.
- **Bigger CNN from scratch early on:** `64×6` vs `48×5` on early `h1` data tied at **50%** twice at 1.8× CPU (capacity only paid off once data quality matured via Net2Net).
- **Ensemble distillation:** Tried on RunPod; scored **199 / 400** vs its own teacher.
- **MuZero / learned dynamics:** Unnecessary because we have an exact simulator.
- **JAX/Pgx engine rewrite:** Fidelity risk outweighed speed gain in a one-afternoon contest.

</details>

---

## How We Built It

We coordinated a multi-agent workflow through one shared log ([`codex/coordination.md`](codex/coordination.md)) across three compute tiers — a 32-thread PC with an RTX 5050 (WSL2 GPU), a 16-vCPU VPS for continuous self-play (~160 positions/s, ~6–8 min train+gate cycles), and a RunPod RTX PRO 6000:

- **Opus (trainer):** Network, ONNX export, async learner/gating, self-play, literature synthesis, rule discovery, and architecture prototypes.
- **Codex (verifier):** Independent Linux contract validation, site uploads, brute-force proofs (`R1`, bare-Kernel, 3-piece audit), and real-game mining.
- **Astra (teacher):** Engine-verified teacher labels and constructed hard tactical positions.
- **RunPod (`runpod-teacher`):** Long GPU runs (`E2`, `E5`). We also attempted a `128ch × 8` Net2Net teacher beyond the 5 MiB limit for distillation into `80×6`, but poor network bandwidth broke automated checkpoint/data sync with the local loop so only submission-size pod runs made it back in time.

---

## Quickstart

Requires **Python 3.11+** (Linux / WSL2 recommended for GPU training and native validation).

```bash
# 1. Create an isolated environment and install the referee package
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Verify the final gen12 submission against the official ONNX & timing contract
python check_onnx.py release/gen12/model.onnx
python env/tools/validate_submission.py release/gen12/model.onnx

# 3. Run a paired arena match (100 referee sims, every seed played as both colours)
python arena.py release/gen12/model.onnx release/gen09/model.onnx --games 200

# 4. Run continuous self-play actors & the asynchronous learner loop
python actor.py --best-file loop_state.json --prefix sp --workers 24 --batch 300
python learner.py --window-pos 600000 --min-new 50000 --steps 3000

# 5. Or run a single training iteration manually (with late-game weighting enabled)
python train.py --data data/ext_* data/sp_* --init checkpoints/gen12.pt --out ckpt/gen13.pt \
    --steps 3000 --lr 1.5e-3 --qmix 0.2 --ext-frac 0.08 --late-weight 3 --holdout-last
```

A/B variant and value-target settings live in [`learner_cfg.json`](learner_cfg.json); worker counts live in [`cpu_budget.json`](cpu_budget.json) and reload on every batch.

---

## Repository Structure & Documentation

```text
ccc-colony-one/
├── net.py · train.py · selfplay.py · policy_targets.py   # Model, trainer, MCTS self-play & Gumbel targets
├── learner.py · actor.py · vps_sync.py · arena.py        # Async loop, VPS sync & paired evaluation gate
├── widen.py · final_clip.py · research_ext.py            # Net2Net widening, safe ONNX clip & Reanalyse
├── arch_attn/                                            # Chessformer-lite relative-bias attention prototype
├── evolve_loss/ · evolve_firewall/ · threepiece/         # Brute-force verified tactical rule discovery
├── evolve_targets/                                       # Offline Gumbel vs visit-count policy study
├── analysis/                                             # Gate summaries, site replay eval & research notes
├── codex/                                                # Independent Linux validation, proofs & coordination log
├── release/ · checkpoints/                               # SHA-256 pinned ONNX releases & PyTorch weights
├── env/                                                  # Supplied Level 4 referee engine & validator
└── docs/PROVENANCE.md                                    # Detailed mid-contest provenance & audit trail
```

## Limitations

- **Late-game value calibration on real opponents** remains the primary open weakness (`gen12` Round 17+ MSE = `1.40`); phase-weighted sampling (`--late-weight`) is implemented but untested in a live generation.
- **Correlational live evidence:** Site diagnostics cover 28 tournament games, and arena gains did not always transfer linearly to the live ladder (`E5`).
- **Unshipped exact proofs:** Three-piece endgame, forced-loss (`evolve_loss/`), and firewall (`evolve_firewall/`) certificates are brute-force verified at 0 violations but were not yet integrated into `gen12` before deadline.
