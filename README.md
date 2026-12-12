# Meta-Calibration GRPO for Imperfect 1-Bit Stacked Intelligent Metasurfaces

**A critic-free reinforcement-learning agent that learns a device's hidden hardware imperfections from measured reward alone, hands a corrected model to a fast gradient solver, and meta-learns that knowledge across devices and user mobility.**

**Ayush B. Patel** and Abhishek Jindal · DA-IICT · *Manuscript in preparation*

**[Project page](https://ayush010104.github.io/sim-meta-calibration-grpo/)**

<p align="center"><img src="docs/assets/og-preview.png" width="720" alt="Meta-Calibration GRPO overview"></p>

---

## Highlights

- **3.4×** the worst-user rate of the strongest model-based design (**7.8×** vs. the ideal-model design) with phase, amplitude, geometric, channel-estimate and feedback impairments all active.
- Up to **95%** of oracle performance, and **100%** of held-out test channels improved, across multiple devices and SIM sizes.
- Recovers the physical parameters themselves (amplitude imbalance within ±0.02, layer misalignment error cut **5.7×**) from scalar rate feedback only, with no gradient through the hardware.
- **Meta-Calibration-GRPO** (Reptile over devices): **2.8×** zero-shot rate and **5–10× fewer** measurements to calibrate an unseen device.
- **Feedback-conditioned in-context policy** (new): the best of five meta-trained policies for fast-moving users with stale channel estimates, **+7.1%** over the best heuristic (95% CI excludes zero, paired evaluation).

## Motivation

A stacked intelligent metasurface (SIM) is a stack of programmable metasurface layers that beamforms directly in the wave domain, a candidate technology for 6G. With low-cost **1-bit** elements (phase 0 or π), serving several users fairly (max-min rate) is a large combinatorial problem.

I first built an exact relaxed-gradient solver (x = tanh(βw), β annealed, smooth minimum of user rates, rounding to {0, π}). Given a **perfect** hardware model it is very strong. Real devices, however, have phase-tuning errors, state-dependent amplitudes, layer misalignment, stuck elements and stale channel knowledge. A model-based design then optimizes a device that does not exist. On the largest system, it keeps as little as:

| Impairment (one at a time) | Rate kept by model-based design |
|---|---|
| Phase-tuning error, 0.5 rad | 6% |
| Weak-state amplitude, 0.5 | 15% |
| Lateral layer misalignment, 0.2 pitch | 12% |
| Stuck elements, 5% | 30% |
| Channel-estimate error, −5 dB | 49% |

<p align="center"><img src="figures/Fig19_impairment_sensitivity.png" width="760" alt="Impairment sensitivity"></p>

**Key insight:** hardware errors belong to the *device* and are shared by every channel. So RL should learn the **device**, and the gradient solver should solve each **channel**.

## Method

<p align="center"><img src="figures/Fig16_gradient_vs_rl_schematic.png" width="760" alt="Gradient method vs Calibration-GRPO"></p>

### 1. Calibration-GRPO (bilevel RL)
- **Outer loop (RL):** a Gaussian GRPO policy over the device model: per-element phase offsets, per-layer state amplitudes, layer spacing and lateral offsets.
- **Inner loop (gradient):** for each candidate model, the relaxed-gradient solver designs a 1-bit configuration.
- **Reward:** the worst-user rate *measured on the real device*. It is scalar, noisy and non-differentiable.
- **Update:** group-relative advantages over antithetic candidates, with common random numbers for variance reduction.
- Works for any number of layers, elements and users.

### 2. Meta-Calibration-GRPO
Reptile over a population of simulated devices from one fabrication batch, with Calibration-GRPO as the inner learner. A new device starts from a learned prior of the batch's shared errors instead of the ideal model.

### 3. Operation with fast-changing channels
After calibration, the remaining loss is channel knowledge: the base station sees a stale, noisy estimate. Each step, a few candidate configurations are probed on the real channel and the best is deployed. A policy proposes the starting points for the gradient solver. It is meta-trained in simulation across user trajectories, then deployed on unseen ones. I compare:
- **Multi-task pre-training** (fine-tuned at test time).
- **Reptile** (gradient-based meta-RL).
- **CAVIA** (adapts only a context vector).
- **Feedback-conditioned (FC) in-context policy (new).** It conditions on the current and previous channel estimates, its last deployed configuration and the measured outcome of that decision, so it adapts *in context* with no test-time gradient steps.
- **FCX (new):** FC plus a CAVIA-style context vector.

## Results

All results are simulation, use exact 1-bit phases {0, π}, and are evaluated on held-out channels, devices and trajectories that were never used for tuning.

### Calibration under all impairments

Worst-user rate (bit/s/Hz), 10 users, 6 × 64 elements, 40 held-out test channels.

| Setting | Gradient, ideal model | Gradient, amplitude-aware | **Gradient + Calibration-GRPO** | Gradient, oracle model |
|---|---|---|---|---|
| Phase error + amplitude imbalance | 0.065 | 0.170 | **0.310** | 0.411 |
| + layer-spacing error | 0.056 | 0.161 | **0.291** | 0.386 |
| All impairments (incl. −10 dB channel error, 5% noisy feedback) | 0.032 | 0.081 | **0.276** | 0.328 |

<p align="center"><img src="figures/Fig17_gradient_vs_rl_results.png" width="760" alt="Gradient vs Calibration-GRPO results"></p>

### Across SIM sizes and devices

| Configuration | Ideal-model gradient | Amplitude-aware | **Calibration-GRPO** | Oracle | Share of oracle |
|---|---|---|---|---|---|
| 5 users, 4 × 36 | 0.277 | 0.405 | **0.781** | 0.819 | **95%** |
| 8 users, 5 × 49 | 0.079 | 0.155 | **0.392** | 0.441 | **89%** |
| 10 users, 6 × 64, mild impairments | 0.198 | 0.281 | **0.390** | 0.446 | 87% |
| 10 users, 6 × 64 | 0.033 | 0.061 | **0.259** | 0.332 | 78% |
| 10 users, 6 × 64, second device | 0.038 | 0.118 | **0.262** | 0.354 | 74% |

<p align="center"><img src="figures/Fig20_calibration_configurations.png" width="760" alt="Calibration across configurations"></p>

### Meta-calibration on unseen devices

- About **2.8×** the rate *before any measurement* on a new device.
- Matches from-scratch calibration with **5–10× fewer** rate measurements.
- **+50–60%** final worst-user rate on all three held-out devices.

<p align="center"><img src="figures/Fig18_meta_calibration_new_devices.png" width="760" alt="Meta-calibration on new devices"></p>

### Fast-changing channels with stale estimates

Probing with warm starts recovers the entire channel-estimate loss under slow fading (**+88%** over blind design). Under fast fading (ρ = 0.7, 10 m/s), meta-trained policies give a further gain over the strongest heuristic. The comparison uses 8 held-out trajectories × 100 steps, with noise paired across methods:

| Policy | Mean worst-user rate | Gain over warm-start heuristic [95% CI] | Trajectories won |
|---|---|---|---|
| Warm-start heuristic | 0.191 | — | — |
| Multi-task pre-training | 0.201 | +5.4% [+1.6, +9.1] | 8 / 8 |
| Reptile | 0.203 | +6.7% [+2.5, +10.8] | 7 / 8 |
| CAVIA | 0.202 | +5.9% [+1.3, +10.5] | 7 / 8 |
| **FC in-context (new)** | 0.202 | **+6.0%** [+1.9, +10.1] | **8 / 8** |
| **FCX (new)** | **0.204** | **+7.1%** [+2.8, +11.4] | 7 / 8 |

<p align="center"><img src="figures/Fig21_csi_probing_operation.png" width="760" alt="Operation under stale CSI"></p>

## Takeaways

1. **Use RL where it is irreplaceable.** Gradients are excellent given a correct model. RL adds the most value as a *calibrator* that learns the model from black-box feedback.
2. **Learn at the right level.** Learning the device (shared across channels), rather than a configuration per channel, turns an intractable per-channel search into a tractable calibration problem.
3. **Meta-learning pays when tasks share structure.** Devices from one batch and trajectories from one environment share structure, so a meta-learned prior transfers to new ones.

## Repository structure

All modules in `src/` are flat; run scripts from inside `src/`.

| Component | Files |
|---|---|
| SIM physics, channels, moving users | `env_ris.py`, `moving_user_env.py`, `physics.py`, `big_sys.py` |
| Impairment library (phase, amplitude, geometry, stuck elements, channel error, noisy feedback) | `impair_lib.py` |
| Calibration-GRPO | `calibration_full.py`, `calibration_lit.py`, `calibration_cfg.py` |
| Meta-Calibration-GRPO | `meta_calibration.py` |
| Impairment sensitivity study | `sens_sweep.py` |
| Operation under stale channel estimates | `probe_test.py`, `probe_rl.py` |
| Meta-RL comparison (multi-task, Reptile, CAVIA, FC, FCX) | `mrs_meta_rl_study.py`, `mrs_run_study.sh` |
| GRPO agent for 1-bit phases (von Mises policy, group-robust advantage) | `grpo_ris.py` |
| Figures | `gen_fig16_17.py`, `gen_fig18.py`, `gen_fig19_21.py` |

The remaining scripts in `src/` are the earlier development stages of the project: mobility ensembles, meta-learning variants, unrolled optimizers and baselines.

Results from every run reported above are in [`results/data`](results/data) and [`results/logs`](results/logs).

## Reproducing the main results

```bash
pip install -r requirements.txt
cd src

# Calibration-GRPO with all impairments
python3 calibration_full.py 500 48 all

# Calibration-GRPO for any configuration: K M L level device_seed updates candidates tag
python3 calibration_cfg.py 10 64 6 moderate 7 400 48 c10_mod

# Meta-calibration across devices
python3 meta_calibration.py train 30 25
python3 meta_calibration.py eval 100

# Impairment sensitivity for a given system size (K M L)
python3 sens_sweep.py 10 64 6

# Operation under stale channel estimates and the meta-RL comparison
python3 probe_test.py 8 100
./mrs_run_study.sh

# Figures
mkdir -p paper_figures && python3 gen_fig16_17.py && python3 gen_fig18.py && python3 gen_fig19_21.py
```

## Citation

Manuscript in preparation. Citation details will be added on submission.

## License

Copyright © 2026 Ayush Brijesh Patel. All rights reserved.

This code accompanies a manuscript in preparation and is shared for review and reference only. No license is granted to copy, modify or redistribute it without written permission from the author.
