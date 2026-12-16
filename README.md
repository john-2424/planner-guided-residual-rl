# Planner-Guided Residual RL for Robust Pick-and-Place

**Across 3 seeds, the hybrid held grasp success at 0.46-0.74 over 2-12 cm object-pose perturbation; the planner alone fell 1.00 → 0.17 and RL-only failed at every level.**

![Grasp success vs object-pose perturbation: planner only and four hybrid variants, 3 seeds](results/m3/plots/m3_comparison.png)

*Grasp success vs object-pose perturbation (XY offset; Z and yaw offsets scale with it). Planner only (blue) and four hybrid variants; error bars are the 25th/75th percentiles across 3 training seeds, 100 evaluation episodes per seed per point. The dashed grey line is an earlier single-seed hybrid run, kept as a reference.*

## The problem

A classical pick-and-place pipeline is reliable when the object is where the planner thinks it is, and brittle when it is not. Here the planner commits to a trajectory for the **nominal** cube pose; the cube is then moved by an offset the planner never sees. At 0 cm offset the planner succeeds every time; by 12 cm it succeeds 17% of the time.

The question: can a small learned correction recover robustness **without discarding the classical prior**?

## Method

**Classical backbone (11 phases).** HOME → APPROACH → PRE_GRASP → GRASP_DESCEND → GRASP_CLOSE → LIFT → TRANSFER → PLACE_DESCEND → RELEASE → RETREAT → RETURN_HOME, with:
- RRT* sampling-based motion planning in joint space,
- damped-least-squares inverse kinematics for Cartesian sub-goals,
- a joint-space PD controller,
- a geometric grasp-validity check in the cube's frame (both fingertips below the cube top, cube centre bracketed by the fingers, finger axis perpendicular to the gripped faces).

**Phase-gated PPO joint residual.** A PPO policy (TorchRL) adds a bounded joint-position correction to the planner's target:

```
q*_t = q_plan_t + ρ · a_t · 1[φ_t ∈ {PRE_GRASP, GRASP_DESCEND}],   a_t ∈ [-1, 1]^7,   ρ = 0.15 rad
```

The residual is exactly zero in every other phase, so lift, transfer and place stay fully classical. The PD controller tracks `q*_t` instead of the raw planner target.

**Two extensions (2×2 ablation).**
- **Confidence-gated residual:** an 8th action channel `g_t ∈ [0, 1]` scales the residual, with a small per-step penalty on `g_t` so the policy learns to stay out of the way where the planner already suffices.
- **Learned grasp gate:** a small MLP classifier (10 features → 64 → 64 → 1) trained on logged grasp attempts; it can only veto an attach that the geometric check approves, never approve one the check rejects. Validation accuracy 0.987 (80/20 split of 18,934 logged attempts).

**Baselines.** *Planner only* (no residual) and *RL only* (the same PPO policy acting without the PD + IK backbone).

## Results

All numbers are mean grasp success across 3 training seeds, 100 evaluation episodes per seed per cell, read from `results/m3/eval_aggregate.json`. The perturbation level is the XY offset; Z and yaw offsets scale with it.

**Planner vs hybrid vs RL only**

| Perturbation (cm) | Planner only | Hybrid (planner + residual) | RL only |
|---:|---:|---:|---:|
| 0 | 1.00 | 0.63 | 0.00 |
| 2 | 0.57 | 0.70 | 0.00 |
| 4 | 0.41 | 0.73 | 0.00 |
| 6 | 0.37 | 0.74 | 0.00 |
| 8 | 0.26 | 0.63 | 0.00 |
| 10 | 0.19 | 0.56 | 0.00 |
| 12 | 0.17 | 0.46 | 0.00 |

**Hybrid variants (2×2 ablation)** (`results/m3*/eval_aggregate.json`)

| Perturbation (cm) | A: baseline | B: + confidence gate | C1: + learned grasp gate | C2: both |
|---:|---:|---:|---:|---:|
| 0 | 0.63 | 0.64 | 0.61 | 0.66 |
| 2 | 0.70 | 0.65 | 0.60 | 0.61 |
| 4 | 0.73 | 0.78 | 0.72 | 0.83 |
| 6 | 0.74 | 0.80 | 0.75 | 0.80 |
| 8 | 0.63 | 0.65 | 0.68 | 0.61 |
| 10 | 0.56 | 0.55 | 0.53 | 0.55 |
| 12 | 0.46 | 0.42 | 0.53 | 0.41 |

**What this shows**
1. **The classical backbone is load-bearing.** RL only never completes a grasp; the same policy on top of the planner does.
2. **The residual flattens the planner's cliff** from 2 cm onward, but **it costs nominal success**: at 0 cm the hybrid (0.63) is well below the planner (1.00). The confidence gate was added to target this regression; it does not close the gap.
3. **No variant dominates.** Each variant is best in a different perturbation range; the highest single cell is C2 at 4 cm (0.83).

## Reward hacking: caught and fixed

An early reward paid a per-step proximity term. The policy found the shortcut: it **hovered near the cube to farm the proximity reward** instead of descending to grasp. The fix replaced the per-step term with one-time distance milestones (8 cm, 5 cm, 3 cm), each paid once per episode, so the only way to earn more is to descend further (see the reward-shaping block in `src/config.py`).

Other issues found and fixed along the way: a velocity residual reformulated as a position residual; an attractor centred on the nominal rather than the perturbed pose; a grasp check that was too lenient; and a Cartesian settle step for sub-centimetre IK drift.

## Negative results

- **Perturbation curriculum.** A linear easy-to-hard ramp interacted badly with the warm-started actor; the reported runs train on the full perturbation range from the first episode (`CURRICULUM_RAMP_EPISODES = 0`).
- **Full-orientation perturbation.** Pitch and roll offsets are wired in but switched off (`PERTURB_PITCH_RANGE = PERTURB_ROLL_RANGE = 0.0`): absorbing them alongside XY, Z and yaw needed more than the 1 M-frame training budget.

## Engineering

- **Parallel simulation:** PPO collects from 8 PyBullet worker processes; 1 M frames per seed takes about 11 hours on CPU (no GPU used).
- **Resource exhaustion under multiprocessing:** PyTorch's default tensor sharing on Linux opens one file descriptor per shared tensor, which exhausted the per-process limit on long runs; the training code switches to the `file_system` sharing strategy (and long runs raise `ulimit -n`).
- **Idempotent multi-seed runner:** `src/rl/multi_seed.py` skips any seed whose checkpoint or evaluation file already exists, so a crashed multi-day run resumes without losing work, and `src/evaluations/aggregate_seeds.py` writes the cross-seed JSON used above.

## Scope and limits

- **Simulation only:** PyBullet with the Franka Emika Panda model; no physical robot.
- **State-based:** the policy observes simulator state (joint states, end-effector pose, cube pose); there is no camera or perception in the loop.
- **One task, one object:** a single cube pick-and-place; perturbation in XY, Z and yaw only.
- **3 training seeds** per configuration; 100 evaluation episodes per seed per cell.

## Repository layout

```text
src/
  main.py                  single CLI entry point (python -m src.main <command>)
  config.py                every experiment constant in one place
  planner/rrtstar.py       RRT / RRT* joint-space planner
  controller/pd.py         joint-space PD controller
  sim/                     PyBullet world, Panda interface, IK, grasp check
  trajectory/              trajectory interpolation
  demo/                    GUI demos (classical and residual)
  rl/                      Gymnasium env, reward, perturbation, PPO training,
                           evaluation, multi-seed runner, learned grasp gate,
                           per-step rollout diagnostics (trace_rollout.py)
  evaluations/             plotting and cross-seed aggregation
  utils/                   logging helpers
results/
  m1/plots/                classical pipeline plots
  m2/                      single-seed residual run: eval_results.json, plots/
  m3/                      3-seed baseline (A): eval_aggregate.json, plots/, grasp_gate.pt
  m3_gated/                B: confidence-gated residual
  m3_lgg/                  C1: learned grasp gate
  m3_full/                 C2: both extensions
```

Included: evaluation JSONs, plots and the trained grasp-gate classifier (`results/m3/grasp_gate.pt`, 24 KB). Not included: policy checkpoints, TensorBoard logs and the raw grasp-attempt logs; the commands below regenerate them.

## How to run

Python 3.10. All commands run from the repository root.

```bash
conda create -n residual-rl python=3.10 -y
conda activate residual-rl
python -m pip install -r requirements.txt
python -c "import torch, torchrl, tensordict, pybullet, gymnasium; print('imports ok')"
```

**Classical pipeline demo (PyBullet GUI)**

```bash
python -m src.main pick-place
```

**Single-seed residual policy** (about 11 h per training run on CPU)

```bash
python -m src.main train                    # hybrid (planner + residual)
python -m src.main train --mode rl_only     # RL-only baseline
python -m src.main eval                     # planner only / hybrid / RL only at 7 perturbation levels
python -m src.main residual-demo            # GUI demo of the trained hybrid policy
```

**Three-seed ablation**

```bash
ulimit -n 65535    # Linux only, for long multi-worker runs

# A: baseline
python -m src.main multi-seed --seeds 0 1 2 --modes hybrid rl_only --root results/m3
python -m src.main aggregate-seeds --index results/m3/multi_seed_index.json --out results/m3/eval_aggregate.json

# B: set RESIDUAL_USE_GATE = True in src/config.py, then
python -m src.main multi-seed --seeds 0 1 2 --modes hybrid --root results/m3_gated
python -m src.main aggregate-seeds --index results/m3_gated/multi_seed_index.json --out results/m3_gated/eval_aggregate.json
# set RESIDUAL_USE_GATE = False again afterwards

# Learned grasp gate: train on the grasp attempts logged during A and B
python -m src.main train-grasp-gate --dataset results/m3/grasp_dataset.jsonl --out results/m3/grasp_gate.pt

# C1 and C2 are evaluation-only (no retraining): set GRASP_GATE_MODE = "learned_filter" in src/config.py,
# copy results/m3 -> results/m3_lgg and results/m3_gated -> results/m3_full,
# and delete the copied eval_results.json / eval_aggregate.json files.

# C1 (RESIDUAL_USE_GATE = False: Stage A checkpoints)
python -m src.main multi-seed --seeds 0 1 2 --modes hybrid rl_only --root results/m3_lgg --eval-only
python -m src.main aggregate-seeds --index results/m3_lgg/multi_seed_index.json --out results/m3_lgg/eval_aggregate.json

# C2 (RESIDUAL_USE_GATE = True: Stage B checkpoints have the 8-channel actor)
python -m src.main multi-seed --seeds 0 1 2 --modes hybrid --root results/m3_full --eval-only
python -m src.main aggregate-seeds --index results/m3_full/multi_seed_index.json --out results/m3_full/eval_aggregate.json

# restore the defaults afterwards: RESIDUAL_USE_GATE = False, GRASP_GATE_MODE = "heuristic"

# Figure at the top of this README
python -m src.evaluations.plot_m3_comparison
```

The main switches (`RESIDUAL_USE_GATE`, `GRASP_GATE_MODE`, the perturbation ranges and levels, the PPO budget and worker count) are all in `src/config.py`.

## Credits

Built on [PyBullet](https://github.com/bulletphysics/bullet3) (the Franka Emika Panda, table, plane and cube models are loaded from `pybullet_data` and are not redistributed here), [TorchRL](https://github.com/pytorch/rl) and [TensorDict](https://github.com/pytorch/tensordict), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [PyTorch](https://pytorch.org/).

Graduate Robot Learning course project, Spring 2026.

## License

Apache-2.0. See [LICENSE](LICENSE).
