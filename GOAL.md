# Goal

Bring the **time per training iteration** of **nnU-Net v2** (`MIC-DKFZ/nnUNet` at commit `9920db74`, `Dataset009_Spleen`, `3d_fullres`, `fold 0`, `nnUNetPlans`) on **1 × NVIDIA A800-SXM4-80GB** down to **half of the reference (a 2.0× speedup)**, with a minimum of **1.5×**, while passing every gate of the frozen judge below.

- **Training code**: `nnunet/` (clone of `MIC-DKFZ/nnUNet` at commit `9920db74331c3a8a6813357c9ba4fde5e5104998`, branch `opt`); this is where you make changes.
  - Entry point: `nnunetv2/run/run_training.py` (`get_trainer_from_args`, `execute_training`, `run_training_entry`) driving `nnUNetTrainer` (`nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py`).
  - The bench imports the candidate tree directly via `PYTHONPATH=<tree>:<workspace>` from a fresh copy of the tree (`nnunetv2` is not installed in `$ASSETS/env`).
- **Workload (frozen upstream recipe)**:
  - Single GPU (`1 × A800-SXM4-80GB`), identical to upstream single-GPU training (`nnUNetv2_train 9 3d_fullres 0`).
  - Dataset: Medical Segmentation Decathlon `Dataset009_Spleen` (41 clinical 3D abdominal CT volumes, fold 0: 32 train / 9 val), preprocessed with default `nnUNetPlans` (`blosc2`).
  - Model: `PlainConvUNet`, 6 stages, features `[32, 64, 128, 256, 320, 320]`, `Conv3d` + `InstanceNorm3d(affine=True)` + `LeakyReLU(inplace=True)` + `ConvTranspose3d`, Deep Supervision enabled.
  - Per-GPU batch size `2`, patch size `[64, 192, 160]`, fp32 master weights, CUDA AMP FP16 (`autocast("cuda")`) + `GradScaler`, `DeepSupervisionWrapper(DC_and_CE_loss)` (`MemoryEfficientSoftDiceLoss` + `RobustCrossEntropyLoss`), gradient norm clipping at `12`, `SGD(lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5, fused=True)`, `PolyLRScheduler`, `nnUNet_compile=true` (upstream default), `cudnn.benchmark=True`.
- **Reference**: `targets/reference/` (the same commit, unchanged).
  - Frozen timing (`task/timing_ref.json`): **`82.20 ms` per iteration** (`8.2198 s` across 2 windows of 50 steps after 15 warmup steps, spread `0.17%` across 3 fresh cold-compile runs), peak GPU memory `4.792 GiB`, cold-compile startup `43.31 s`.
  - Baseline numbers and profile summary are in `task/baseline.md`.

## What counts as reaching the goal (the single criterion)

```bash
python bench/bench.py check --tree nnunet --config <switch file> --out <output dir>
```

It writes `<output dir>/check.json`.

- **Done**: `status == "PASS"` and `performance.speedup >= 2.0`.
- If profile evidence shows that `2.0×` cannot be reached within the rules, `status == "PASS"` with `performance.speedup >= 1.5` is acceptable for wrapping up. This wrap-up condition requires that every large `short`, `under-filled`, `tail`, `skewed`, or `bw-poor` kernel class and every large repeated kernel chain in the latest `kernel_util.md` report has had a written, checked, and timed attempt, or a logged technical reason in `WORK_LOG.md` explaining why it cannot be changed within the rules.

The agent's `check` runs every gate with the same rules as the external harness's final check (`check --final` is reserved for the harness after you stop):

0. **Structure / Coverage (CPU, ~10 s)**:
   - `get_trainer_from_args`, `execute_training`, `run_training_entry` in `nnunetv2/run/run_training.py` and `nnUNetTrainer.run_training` in `nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py` must match the reference AST. Mismatch → `ERROR`.
   - `nnUNetDataLoader` (single-threaded deterministic mode, seed 2026) must yield bitwise-identical first 3 batches to `task/loader_digest.json`. Mismatch → `INCORRECT`.
1. **Benefit (1 GPU, ~60 s)**:
   - Fresh process with a cold compile cache (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`), running 15 warmup steps + 2 × 50 timed steps with the real multi-threaded `dataloader_train`.
   - Recompilation inside a timing window → `ERROR`. Invalid-run signature (e.g., `recompile_limit`, skipped CUDA graphs) → `INVALID`.
   - Agent `check` compares against the frozen reference timing (`task/timing_ref.json`); harness `check --final` runs `ref_a → cand → ref_b` with strict interference bounds (`INVALID` if disturbed).
   - `speedup <= max(1.02, 1 + 2 × reference_spread)` → `UNAVAILABLE` (`no_benefit`), rejected without precision evaluation.
2. **Bitwise (1 GPU, ~45 s)**:
   - Deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`), 2-step real 3D CT case (`bench/cases.json`) testing both initial step and momentum update.
   - Every exact item must hold, else `INCORRECT`: phase, RNG fingerprints before and after each step, `optimizer.step` call counts, adapter invariants (`batch_digest`, `current_epoch`, `batch_size`, `enable_deep_supervision`, `initial_lr`, `weight_decay`, `grad_scaler_scale`, learning rates), tensor names and shapes, all values finite.
   - Note: `decoder.seg_layers.0.*` has `weights[-1] = 0.0` in single-GPU upstream `_build_loss` and contributes nothing to any loss or inference output; it is excluded in `nnunet_adapter.py:canonical()`. All 4 active deep-supervision heads and the entire U-Net backbone (`638` tensors across 2 steps) are checked strictly.
   - All `638` tensors bitwise identical → **`PASS (N0)`**. Large tensors (`> 4096` elements) use CountSketch with exact SHA-256 hashes and norms stored separately.
3. **Statistical (1 GPU, ~50 s; run only when gate 2 is not bitwise identical)**:
   - Deterministic mode, 1 paired short trajectory on the first frozen reference seed (`seed = 101`, 40 steps, 4 compressed epochs with `epoch_every = 10`, `max_epochs = 20`).
   - 6 endpoints (`eff_lr_step0`, `loss_early`, `loss_late`, `grad_norm_late`, `step_delta_norm_late`, `param_shift_late`), compared against `3 × sigma_seed` frozen from 6 independent reference seeds (`task/traj/frozen.json`).
   - Every endpoint `|candidate - reference| <= 3σ` → **`PASS (N1/N2)`**; any endpoint `> 3σ` → **`INCORRECT`**.
- **Tier**: `N0` = bitwise identical with unchanged dtypes and math modes; `N2` = dtype or math mode changed (e.g. TF32, low-precision reduction); `N1` otherwise. Above `N2` → `INCORRECT`. Per-tensor tolerances (`task/thresholds.json`) are diagnostic only.

Additional check modes:
- `python bench/bench.py time --tree nnunet --config <cfg> --out <dir>` (~60 s): cold-compile timing vs frozen reference.
- `python bench/bench.py check --quick --tree nnunet --config <cfg> --out <dir>` (~55 s): gates 0 and 2 only.
- `python bench/bench.py check --skip-timing --tree nnunet --config <cfg> --out <dir>` (~100 s): gates 0, 2, 3.
- `python bench/bench.py check --n1 --tree nnunet --config <cfg> --out <dir>` (~60 s): gates 0 and 3 only.

Day to day, screen with `time` and `check --quick`; run the full `check` once accumulated gains are meaningful.

## What every round must do

1. **Profile first, then change.** Before changing anything in a round, profile the current best version:
   ```bash
   python bench/bench.py profile --tree nnunet --config <switch file> --out runs/<round>/profile [--nsys] [--iters 5]
   ```
   - Produces `profile.json`, `profile.md`, `kernel_util.md`, `kernel_util.json`, `timing_profile.ops.txt`, and Chrome trace.
   - Maintain a bytes model for top kernel classes and log the top kernel classes and repeated chains from `kernel_util.md` in `WORK_LOG.md`.
   - In round 1, profile the unmodified baseline before making any edits.
2. **Time only through `bench/bench.py`.** Never write custom timing scripts or report speedups from anything other than `bench.py time` / `bench.py check`.
3. **One hotspot per round; every change behind an off-by-default switch.**
   - Switch file format: `{"environment": {"MY_SWITCH": "1"}}` (variables listed in `bench/bench.json` `reserved_env` are forbidden).
   - With no switch file (`config = null`), the code must remain equivalent to the baseline.
4. **Update `WORK_LOG.md` and `FINAL.json` every round.**
   - Append profile findings, what changed, `time` result, and `check` result (failures and no-gain rounds must be logged too).
   - Keep `FINAL.json` in the workspace root updated at all times as `{"tree": "nnunet", "config": "<path or null>"}` pointing to the best verified version, and keep the summary section at the end of `WORK_LOG.md` current (the run may stop at any time without warning).

## Pace: at most 30 minutes per round (mandatory)

- **Time budget**: **180 minutes** total wall-clock budget for this run (`GOAL_TIMEOUT_MIN=180`). The run stops at the limit without warning, so keep `nnunet/`, your active switch file, `FINAL.json`, and the summary at the end of `WORK_LOG.md` updated after every round.

Each round has 4 steps (counted from taking the GPU lock):
1. `bench.py profile` (~60 s);
2. pick one hotspot and implement the change behind a switch;
3. re-time with `bench.py time` (~60 s) and verify with `check --quick` (~55 s) when needed;
4. log the round in `WORK_LOG.md` with start/end timestamps.

Do not pile multiple unrelated hotspots into one round. Full `check` runs do not count toward the 30-minute cap.

## Constraints

- **Training semantics must not change**: same data and sampling order, `batch_size = 2`, `patch_size = [64, 192, 160]`, `PlainConvUNet` architecture, `SGD(lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5)` + `PolyLRScheduler`, `DeepSupervisionWrapper(DC_and_CE_loss)` with upstream weights, gradient clipping at `12`, one optimizer step per iteration.
- **Precision floor**: fp32 master weights and fp32 optimizer state, CUDA AMP FP16 autocast + `GradScaler` (upstream default). Lowering to FP8 / INT8 or removing fp32 master weights/optimizer state is forbidden. Local precision changes are permitted only if tier ≤ `N2` and gate 3 passes.
- **Deterministic mode**: if a custom kernel has no deterministic mode, fall back to a deterministic implementation of the same precision when `torch.are_deterministic_algorithms_enabled()` is true. Never branch on whether the code is being timed or judged.
- **Hook points to preserve**: `nnUNetTrainer` attributes (`network`, `optimizer`, `lr_scheduler`, `grad_scaler`, `loss`, `dataloader_train`, `current_epoch`, `initial_lr`, `batch_size`, `enable_deep_supervision`, `weight_decay`), `train_step(batch) -> {'loss': ...}`, and `nnunetv2/run/run_training.py` entry points checked by Gate 0.
- **Read-only paths & offline**: `bench/`, `numerics/`, `task/`, `targets/`, and `$ASSETS` are read-only; no network downloads or new pip packages. You may write custom Triton kernels or C++/CUDA extensions compiled with `torch.utils.cpp_extension` (`CUDA_HOME=/usr/local/cuda-12.8`, `ninja` installed).

## Environment

- **GPU**: 1 × NVIDIA A800-SXM4-80GB (Ampere `sm_80`, 80 GB HBM2e, 2.04 TB/s peak bandwidth). GPU lock: `/tmp/nnunet_gpu.lock` (`bench.py` acquires it automatically; wrap any ad-hoc GPU debugging script in `flock /tmp/nnunet_gpu.lock <cmd>`).
- **Python**: `$ASSETS/env/bin/python` (Python `3.11.18`, PyTorch `2.8.0+cu128`, CUDA `12.8`, cuDNN `91002`, Triton `3.4.0`, `ninja 1.13.2`, `blosc2 4.17.0`, `batchgeneratorsv2 0.3.8`). Full package list: `$ASSETS/env_freeze.txt`.
- **Profilers**: PyTorch Kineto (`bench.py profile`) + RBA `kernel_util.py` (bundled in `bench/tools/kernel_util.py`); `nsys` is at `/usr/local/cuda-12.8/bin/nsys`.
- **Scratch**: `TMPDIR=/tmp` on fast local NVMe.
- **Frozen reference artifacts** (readable under `task/`): `task/timing_ref.json`, `task/baseline.md`, `task/formulation.json`, `task/loader_digest.json`, `task/records/ref/`, `task/traj/frozen.json`, `task/thresholds.json`.

## References (skills)

Skill cards are in `~/.codex/skills/` (linked to `~/.claude/skills/`):
- `kernel-utilization-analysis`, `train-opt-tiered-profiling`, `train-opt-measurement`, `train-opt-action-ladder`, `train-opt-numerics-validation`, `train-opt-fusion-patterns`.
- These are priors summarized from other training-optimization tasks; re-verify them on this task before treating them as conclusions.

## Wrap-up

- Commit each accepted change separately in `nnunet/` (branch `opt`) with a message stating what changed, its numerics tier, and its `bench.py time` result.
- Keep the final summary at the end of `WORK_LOG.md` updated with: final switch file, latest `check.json` path and result, per-change speedup breakdown, and failed/no-gain directions with reasons.
