# Faster-nnUNet

**1.42× faster 3D medical image segmentation training on top of nnU-Net v2's default `torch.compile` + AMP FP16 + fused SGD baseline** (and **1.54× faster** full 10-epoch end-to-end training wall-clock; **~2.28× faster** than eager nnU-Net), with **−6.0% peak GPU memory**, **−24.8% cold startup time**, and **lossless Tier N1 statistical equivalence** (max $|z| = 0.015\sigma$ across all 6 trajectory endpoints).

Optimized from [`MIC-DKFZ/nnUNet`](https://github.com/MIC-DKFZ/nnUNet) @ [`9920db74`](https://github.com/MIC-DKFZ/nnUNet/commit/9920db74331c3a8a6813357c9ba4fde5e5104998) (`nnunetv2 2.9.0`) using [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Claude Code + `glm-5.3`) under a frozen, tamper-evident judge (`evaluator_sha256: 4952da7d85e037610949e1f640e550d8b89489bab20126c0e1a1ac240b154552`).

> Upstream documentation is preserved verbatim in [README.upstream.md](README.upstream.md).

---

## Headline Results

Workload: **MSD `Dataset009_Spleen`**, `3d_fullres`, `fold 0`, default `nnUNetPlans` (`PlainConvUNet`, 6 stages `[32, 64, 128, 256, 320, 320]`, `patch_size = [64, 192, 160]`, `batch_size = 2`, AMP FP16 + `GradScaler`, Deep Supervision `DC_and_CE_loss`, `SGD(lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5, fused=True)`), single **NVIDIA A800-SXM4-80GB** (CUDA 12.8, PyTorch `2.8.0+cu128`, cuDNN `91002`, Triton `3.4.0`).

| Metric | Upstream Baseline (`nnUNet_compile=true`) | **Faster-nnUNet (`sw_fused.json`)** | Improvement |
|---|---:|---:|---:|
| **Final Sandwich Step Time** (`ref_a → cand → ref_b`, 100 steps) | `81.70 ms/iter` (`ref_a 81.58`, `ref_b 81.82`) | **`57.52 ms/iter`** | **`1.4204×`** (`ref_spread 0.29%`) |
| **vs. Frozen Reference** (`task/timing_ref.json`, R12 steady check) | `82.20 ms/iter` | **`57.29 ms/iter`** | **`1.4348×`** |
| **vs. Eager Baseline** (`nnUNet_compile=false`, 5-epoch benchmark) | `~131.3 ms/iter` (`32.82 s/epoch`) | **`57.52 ms/iter`** | **`~2.28×`** |
| **Cold Startup to First Iteration** | `44.34 s` (`ref_a 43.94`, `ref_b 44.73`) | **`33.36 s`** | **`−24.8%`** |
| **Peak GPU Memory Allocated** | `4.792 GiB` | **`4.504 GiB`** | **`−6.0%`** |
| **10-Epoch E2E Training Wall-Clock** (`nnUNetTrainer_10epochs`, 3-arm sandwich) | `302.96 s` (`ref_a 314.53`, `ref_b 291.40`) | **`196.24 s`** | **`1.5438×`** |
| **10-Epoch E2E Steady Epoch** (Epochs 2–9, incl. 50-iter online val) | `22.792 s/epoch` | **`16.536 s/epoch`** | **`1.3783×`** |
| **Correctness Gate** (`bench.py check --final`) | Reference (`638/638` bitwise `N0`) | **`PASS` (`Tier N1`, `equivalent`)** | **max `\|z\| = 0.0151σ`** (`< 3.0σ`) |

- **Verified commit & switches**: tag [`rba-final-verified`](../../releases/tag/rba-final-verified) (`035dd614`, `source_digest: f92d23d6a300af480ede8266c3c0a8a74b824295f832bb89915ab4b7b12f41f4`) with [`configs/sw_fused.json`](configs/sw_fused.json) (`NNUNET_NHWC=1`, `NNUNET_FUSED_LOSS=1`).
- **Default behavior untouched**: all optimizations live behind off-by-default environment flags across only 3 files (`nnUNetTrainer.py`, `fused_nhwc_norm.py`, `fused_ds_loss.py`).

---

## Why This Works: Key Technical Findings

Profiling upstream `nnU-Net v2` (`nnUNet_compile=true`) on 1× A800 revealed that **27.1% of total GPU kernel time (`21.8 ms/iter`) was pure layout-conversion waste**: cuDNN's Ampere 3D Tensor Core implicit-GEMM engines operate in `NDHWC` (`channels_last_3d`), whereas PyTorch 2.8 Inductor canonicalizes 5D 3D-CNN buffers back to `NCDHW` (`layout_optimization` in PyTorch 2.8 is 4D-only), forcing **247 `nchwToNhwc`/`nhwcToNchw` 5D volume transposes per step**.

Naive `channels_last_3d` through stock ATen/Inductor actually **regresses to `0.74×`** because `channels_last_3d` *weights* trigger `~22 ms/iter` of `aten::copy_` layout copies inside `convolution_backward` and Inductor's `channels_last` 5D `InstanceNorm3d` reductions are ~2× slower.

`Faster-nnUNet` breaks through this bottleneck with five clean, lossless optimizations:

1. **Zero-Transpose `NDHWC` Activations + `NCDHW` Weights (`NNUNET_NHWC=1`)**:
   - Keeps activations in `channels_last_3d` (`NDHWC`) while leaving convolution weights and fused-SGD momentum buffers in native `NCDHW`, which cuDNN's indexed `fprop`/`dgrad`/`wgrad` engines consume directly with **zero** `nchw↔nhwc` transposes and zero backward weight-copy overhead.
2. **Fused `NDHWC` Triton `InstanceNorm3d + LeakyReLU` + Single-Kernel Finalizers** ([`fused_nhwc_norm.py`](nnunetv2/training/nnUNetTrainer/fused_nhwc_norm.py)):
   - Replaces decomposed Inductor/eager `InstanceNorm3d` + `LeakyReLU` with FP32-accumulated, fixed-reduction-order, atomic-free Triton kernels directly over `NDHWC` activations; fuses ~176 per-step Python finalizer ops across 22 norm layers into single forward/backward Triton finalizers (`_fwd_finalize`, `_bwd_finalize2`).
3. **Part-Based Vectorized Triton Skip-Concatenation**:
   - Eliminates `torch.cat` strided-copy degradation on `channels_last_3d` skip connections and fixes half-masked cross-boundary scalar loads by assigning each Triton program to a single source tensor's channel tile (`cat` time: `7.0 ms → 2.0 ms/iter`).
4. **Zero-Padded 2-Channel Stem Conv Fast Path**:
   - Single-channel (`C=1`) CT inputs are layout-ambiguous in PyTorch/ATen and fall back to `NCDHW`. Zero-padding the stem input to 2 channels and concatenating a zero weight block unlocks cuDNN's `NDHWC` fast path with mathematically identical outputs and gradients.
5. **Fused Deep Supervision `DC_and_CE` Triton Loss (`NNUNET_FUSED_LOSS=1`)** ([`fused_ds_loss.py`](nnunetv2/training/nnUNetTrainer/fused_ds_loss.py)):
   - Consumes `channels_last_3d` multi-scale logits directly (eliminating output `NDHWC→NCDHW` transposes entirely), folds `seg_layer` biases in-kernel, and computes exact multi-scale Soft Dice + Cross-Entropy forward and analytical backward passes in FP32 with fixed reduction order.

---

## Optimization Trajectory (12 Rounds)

Full experiment log: [`WORK_LOG.md`](WORK_LOG.md). Every round was timed in an isolated cold-compile process and gated by `bench/bench.py`.

| Round | Optimization / Investigation | Step Time (ms/iter) | Speedup vs. Frozen Ref | Verdict / Notes |
|---|---|---:|---:|---|
| Baseline | Upstream `MIC-DKFZ/nnUNet@9920db74` (`torch.compile` + AMP FP16 + fused SGD) | `82.20` | `1.0000×` | Frozen reference (`CV 0.17%`) |
| R1 | Stock end-to-end `channels_last_3d` (weights + activations) | `111.06` | `0.7401×` | Rejected; root-caused `22 ms/iter` `aten::copy_` in `conv_bwd` |
| R2 | `max-autotune-no-cudagraphs` / Inductor `layout_optimization` sweep | `80.53` | `1.0207×` | Closed; Inductor 2.8 `layout_optimization` is 4D-only |
| R3 | Eager `NDHWC` activations + `NCDHW` weights + fused Triton `InstanceNorm3d+LeakyReLU` & `cat` | `65.85` | **`1.2483×`** | **FULL PASS (`N1`)** |
| R4 | Part-based grid Triton `cat` (`7.0 → 2.0 ms/iter`) | `61.43` | **`1.3380×`** | **FULL PASS (`N1`)** |
| R5 | `torch.var_mean` stats + seg-bias fold; tested `NNUNET_LOSS_COMPILE` (neutral) | `61.46` | `1.3375×` | Simplification kept (`FULL PASS N1`) |
| R6 | Zero-pad `C=1` CT stem conv to 2 channels + batched zero-fill bias grads | `60.39` | **`1.3613×`** | **FULL PASS (`N1`)** |
| R7 | Optional FP16 shadow weight cache (`NNUNET_W16`) + `cudnn.benchmark_limit=1000` check | `60.42` | `1.3605×` | No gain; kept off by default |
| R8 | Fused Deep Supervision `DC+CE` Triton loss (`NNUNET_FUSED_LOSS=1`) + tile retuning | `58.19` | **`1.4118×`** | **FULL PASS (`N1`)** |
| R9 / R11 | Whole-step CUDA Graph capture (`NNUNET_CUDAGRAPH`) | — | Off | Root-caused: `cudnn.benchmark=True` autotune conflicts with capture |
| R10 / R12 | Fused Triton norm finalizers (`_fwd_finalize`, `_bwd_finalize2`) + stability re-certification | **`57.29`** | **`1.4348×`** | **FULL PASS (`N1`, `\|z\| ≤ 0.015σ`)** |
| **Stage 3** | **External Sandwich Final Judge (`bench.py check --final`, `ref_a → cand → ref_b`)** | **`57.52`** vs `81.70` | **`1.4204×`** | **`PASS` (`final: true`, `\|z\| ≤ 0.0151σ`)** |

### Roofline & Hardware Floor
In the final profile, total GPU kernel time is **`55.3 ms/iter`**, of which the **22 cuDNN 3D convolutions** (frozen shapes, batch size, architecture, and FP16 AMP precision) account for **`40.4 ms/iter` (73.0%)** using cuDNN's autotuned Ampere implicit-GEMM engines (`benchmark_limit` expansion confirmed no faster engine exists). The remaining fused norm/cat/loss/optimizer kernels operate near the A800 HBM bandwidth floor (`~1.65 TB/s` effective).

---

## Verification & Correctness Evidence

### 1. Frozen Judge & Acceptance Controls (Stage 1)
Before optimization began, the judge was frozen ([`judge.sha256`](judge.sha256)) and validated against 8 acceptance tests + `numerics selftest`:
- Unmodified reference (`--quick`): `PASS (bitwise)`, `638/638` tensors identical (`N0`).
- Unmodified reference (full `check`): `UNAVAILABLE (no_benefit)` (`1.0043×`).
- Entry-point AST modification: `ERROR (ast_mismatch)`.
- Skipped `grad_scaler.step`: `INCORRECT (structure)`.
- Detached Dice loss gradient: `INCORRECT (different)` (`step_delta_norm_late = -10.05σ`).
- Mathematically equivalent compile-off reference: `PASS (equivalent)` (`|d| ≤ 0.03σ`).
- **`lr × 1.02` control arm**: rejected by both Gate 2 (`INCORRECT`) and Gate 3 (`eff_lr_step0 = +4990.23σ`).

### 2. Gate 3 Statistical Trajectory Equivalence (`results/final_check.json`)
40-step deterministic trajectory (`seed=101`) compared against the 6-seed frozen reference distribution (`task/traj/frozen.json`, seeds `101–106`, bound `±3.0σ`):

| Endpoint | Frozen `σ_seed` | Candidate Diff | `\|d\| / σ` | State |
|---|---:|---:|---:|---|
| `eff_lr_step0` | `7.98e-8` | `-7.62e-10` | `-0.0096σ` | `within` |
| `loss_early` | `5.12e-2` | `+5.45e-5` | `+0.0011σ` | `within` |
| `loss_late` | `7.14e-2` | `-1.08e-3` | `-0.0151σ` | `within` |
| `grad_norm_late` | `2.94e-1` | `-2.77e-3` | `-0.0094σ` | `within` |
| `step_delta_norm_late` | `2.95e-3` | `-9.61e-6` | `-0.0033σ` | `within` |
| `param_shift_late` | `1.47e-1` | `+1.84e-4` | `+0.0013σ` | `within` |

### 3. Real 10-Epoch End-to-End 3D CT Validation (`results/e2e_summary.json`)
Independent cold-compile 3-arm sandwich (`ref_a → opt → ref_b`) using upstream `nnUNetTrainer_10epochs` (2,500 training iterations + 12-worker online 3D elastic augmentation + 10 online validation passes), followed by full 9-case 3D CT sliding-window validation using the **unmodified upstream predictor**:

| 10-Epoch E2E Metric (`Dataset009_Spleen`, `3d_fullres`, `fold 0`) | `ref_a` (Upstream) | **`opt` (`sw_fused.json`)** | `ref_b` (Upstream) | Comparison |
|---|---:|---:|---:|---|
| Epoch 0 (incl. cold compile) | `94.67 s` | **`32.86 s`** | `71.74 s` | **`2.53×`** (`83.20 → 32.86 s`) |
| Steady Epoch Mean (Epochs 2–9) | `22.793 s` | **`16.536 s`** | `22.791 s` | **`1.3783×`** (`ref spread 0.002 s`) |
| Whole 10-Epoch Train Wall-Clock | `314.53 s` | **`196.24 s`** | `291.40 s` | **`1.5438×`** (`302.96 → 196.24 s`) |
| Epoch 9 `train_loss` / `val_loss` | `-0.7272 / -0.6219` | **`-0.8185 / -0.7106`** | `-0.8236 / -0.7739` | Within baseline range |
| Online `Pseudo dice` (Ep 9 / Best) | `0.7447 / 0.8269` | **`0.8431 / 0.8900`** | `0.8758 / 0.8758` | Matches/exceeds baseline |
| Unmodified Upstream 9-Case 3D CT `Mean Dice` / `IoU` | `0.6979 / 0.5523` | **`0.7183 / 0.5680`** | `0.6168 / 0.4624` | Verified clinically consistent |

---

## Quick Start & Usage

### 1. Environment
Install `Python 3.11`, `PyTorch 2.8.0+cu128` (note: `nnunetv2 2.9.0` explicitly excludes `torch 2.9.*` in `pyproject.toml`), `triton`, `ninja`, and `nnU-Net` dependencies:

```bash
conda create -n faster-nnunet python=3.11 -y
conda activate faster-nnunet
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install ninja psutil pytest
pip install -e .
```

### 2. Run Faster Training
Enable the verified optimization flags during `3d_fullres` training:

```bash
NNUNET_NHWC=1 NNUNET_FUSED_LOSS=1 nnUNetv2_train 9 3d_fullres 0
```

> **Note on Inference / Validation Compatibility**:
> 1. Keep `NNUNET_NHWC` unset (`0`) during inference/validation (`NHWCDecoder` targets the `deep_supervision=True` training path).
> 2. If you want to load a checkpoint trained with `NNUNET_NHWC=1` directly into an **unmodified upstream** `MIC-DKFZ/nnUNet` installation, run our zero-math-change alias-key exporter first:
>    ```bash
>    python scripts/export_upstream_checkpoint.py \
>      /path/to/fold_0/checkpoint_final.safetensors \
>      /path/to/exported/fold_0/checkpoint_final.safetensors \
>      --copy-plan-meta
>    ```

---

## Reproducing the Frozen Judge Results

### 1. Download & Preprocess MSD `Task09_Spleen` (CC-BY-SA 4.0, no approval required)
```bash
export ASSETS=/path/to/nnunet_assets
export nnUNet_raw="${ASSETS}/data/nnUNet_raw"
export nnUNet_preprocessed="${ASSETS}/data/nnUNet_preprocessed"
export nnUNet_results="${ASSETS}/data/nnUNet_results"

python scripts/fetch_msd_spleen.py --out-dir "${ASSETS}/data/raw_tars" --source s3
mkdir -p "${ASSETS}/data/msd_extracted"
tar -xf "${ASSETS}/data/raw_tars/Task09_Spleen.tar" -C "${ASSETS}/data/msd_extracted"

nnUNetv2_convert_MSD_dataset -i "${ASSETS}/data/msd_extracted/Task09_Spleen"
nnUNetv2_plan_and_preprocess -d 9 -c 3d_fullres --verify_dataset_integrity
```

### 2. Run the Frozen RBA Judge (`bench/bench.py`)
Ensure `$ASSETS/env/bin/python` has all dependencies installed **without** a site-packages `nnunetv2` installation (so `bench.py` isolates `targets/reference` and `nnunet` strictly via `PYTHONPATH`):

```bash
# Timing check
ASSETS=/path/to/nnunet_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh time

# Full check (Gate 0 + Timing + Numerics + Trajectory)
ASSETS=/path/to/nnunet_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh check

# Sandwich final evaluation (Reference A -> Candidate -> Reference B)
ASSETS=/path/to/nnunet_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh final
```

### 3. Repository Layout
```text
Faster-nnUNet/
├── nnunetv2/training/nnUNetTrainer/
│   ├── nnUNetTrainer.py           # Off-by-default switch hooks
│   ├── fused_nhwc_norm.py         # Fused NDHWC InstanceNorm3d+LeakyReLU, part-based cat, stem pad
│   └── fused_ds_loss.py           # Fused Deep Supervision DC+CE Triton loss
├── bench/                         # Frozen RBA benchmark & judge (evaluator_sha256 verified)
├── numerics/                      # Frozen RBA precision & trajectory verifier
├── task/                          # Frozen baseline calibration, reference records & 6-seed trajectories
├── formulation/                   # Acceptance arms (control lr×1.02, wrong candidates, legit variant) & traj_loo.json
├── configs/                       # Verified switch configs (sw_fused.json, sw_nhwc.json)
├── results/                       # Stage 3 final_check.json (+ final_check_run/ recordings), e2e_summary.json
├── scripts/                       # fetch_msd_spleen.py, export_upstream_checkpoint.py, reproduce.sh, verify_source_digest.py
├── judge.sha256                   # Judge manifest, taken before optimization started
├── GOAL.md                        # Frozen optimization task specification
├── WORK_LOG.md                    # Complete 12-round optimization log
├── FINAL.json                     # Selected certified candidate & config
└── README.upstream.md             # Original MIC-DKFZ/nnUNet README
```

---

## Acknowledgments

- Built on [`MIC-DKFZ/nnUNet`](https://github.com/MIC-DKFZ/nnUNet) (`Apache-2.0` license, commit `9920db74`).
- Optimized and verified with [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent).
- Dataset: Medical Segmentation Decathlon (`Task09_Spleen`, CC-BY-SA 4.0).
