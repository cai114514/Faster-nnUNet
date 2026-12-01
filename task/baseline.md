# Baseline (`MIC-DKFZ/nnUNet` @ `9920db74`, `Dataset009_Spleen`, `3d_fullres`, `fold 0`)

Measured inside the task sandbox on 1 × NVIDIA A800-SXM4-80GB (CUDA 12.8, PyTorch `2.8.0+cu128`, cuDNN `91002`, Triton `3.4.0`).

## Frozen Timing (`task/timing_ref.json`)

- **Recipe**: `nnUNetTrainer`, `nnUNetPlans`, `3d_fullres`, `fold 0`, `batch_size = 2`, `patch_size = [64, 192, 160]`, `PlainConvUNet` (6 stages: `[32, 64, 128, 256, 320, 320]`), AMP FP16 + `GradScaler`, Deep Supervision (`DC_and_CE_loss`), `SGD(lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5, fused=True)`, `nnUNet_compile=true` (upstream default), `cudnn.benchmark=True`.
- **Timing plan**: 15 warmup steps (cold compile cache) + 2 windows × 50 steps = 100 timed steps.
- **3 independent reference runs**: `8.2110 s`, `8.2238 s`, `8.2246 s`
- **Mean total window time**: **`8.2198 s`** (`0.08220 s / iteration`, **`82.20 ms / step`**)
- **Spread across reference runs**: **`0.17%`** (`window_ratio = 0.9990`)
- **Peak GPU memory allocated**: `4.792 GiB`
- **Startup to first iteration (cold compile)**: `43.31 s`
- **5-epoch reference sanity check (`nnUNetTrainerBenchmark_5epochs`)**: fastest epoch `21.70 s` (250 train steps + 50 val steps), Epoch 5 validation Pseudo-Dice `0.8566`.

## Baseline Profile Summary (5 steady-state iterations, `bench.py profile`)

- **Host time per iteration (profiled)**: `84.6, 84.4, 84.5, 83.8, 83.6 ms`
- **GPU busy fraction**: `96.4%` (`403.53 ms` active kernel time inside `418.46 ms` window; `3,830` kernel launches across `201` kernel classes)
- **Kernel flags**: `short` `0.9%` (`1,340` launches), `under-filled` `2.2%` (`1,010` launches), `tail` `0.2%` (`120` launches), `skewed` `31.3%` (`1,410` launches)

### Top Kernel Classes (5 steady-state iterations)

| Kernel | Calls | Total ms | Share % | Median us | Blocks | SM cov | Waves | Flags |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `cudnn::engines_precompiled::nchwToNhwcKernel<__half, ...>` | 820 | 80.039 | 19.8% | 11.3 | 3840 | 0.95 | 35.56 | skewed |
| `sm80_xmma_wgrad_implicit_gemm_indexed_f16f16_..._64x128x32` | 20 | 31.062 | 7.7% | 1391.9 | 196 | 1.00 | 1.81 | |
| `cudnn::engines_precompiled::nhwcToNchwKernel<__half, ...>` | 415 | 29.591 | 7.3% | 10.4 | 3200 | 0.91 | 29.63 | skewed |
| `sm80_xmma_wgrad_implicit_gemm_indexed_f16f16_..._32x128x32` | 15 | 21.484 | 5.3% | 1081.4 | 180 | 1.00 | 1.67 | |
| `sm80_xmma_dgrad_implicit_gemm_f16f16_..._128x128x32` | 40 | 21.235 | 5.3% | 406.0 | 960 | 0.96 | 8.89 | |
| `sm80_xmma_fprop_implicit_gemm_f16f16_..._256x64x32` | 20 | 20.312 | 5.0% | 914.2 | 3840 | 1.00 | 35.56 | |
| `sm80_xmma_dgrad_implicit_gemm_f16f16_..._256x64x32` | 20 | 17.201 | 4.3% | 938.7 | 3840 | 1.00 | 35.56 | |
| `sm80_xmma_fprop_implicit_gemm_f16f16_..._128x128x32` | 45 | 14.855 | 3.7% | 231.8 | 960 | 0.96 | 8.89 | |
| `sm80_xmma_wgrad_implicit_gemm_indexed_f16f16_..._128x128x32` | 65 | 13.018 | 3.2% | 117.5 | 204 | 0.98 | 1.89 | |
| `sm80_xmma_fprop_implicit_gemm_indexed_f16f16_..._256x32x32` | 15 | 12.871 | 3.2% | 716.5 | 15360 | 1.00 | 142.22 | |
| `sm80_xmma_dgrad_implicit_gemm_f16f16_..._256x32x32` | 5 | 11.898 | 2.9% | 2374.2 | 15360 | 1.00 | 142.22 | |
| `triton_poi_fused__native_batch_norm_legit_native_batch_norm_backward_5` | 15 | 8.243 | 2.0% | 549.5 | 122880 | 1.00 | 1137.78 | |
| `sm80_xmma_dgrad_implicit_gemm_indexed_f16f16_..._256x32x32` | 10 | 7.002 | 1.7% | 700.4 | 15360 | 1.00 | 142.22 | |
| `triton_red_fused__native_batch_norm_legit__to_copy_convolution_3` | 20 | 6.479 | 1.6% | 323.9 | 960 | 1.00 | 8.89 | |
| `triton_red_fused__native_batch_norm_legit_native_batch_norm_backward_3` | 15 | 6.472 | 1.6% | 431.5 | 960 | 1.00 | 8.89 | |
| `triton_poi_fused_leaky_relu_6` | 20 | 5.749 | 1.4% | 287.3 | 122880 | 1.00 | 1137.78 | |

## Frozen Reference Numerics & Trajectories

- **Double-record self-check**: `638 / 638` tensors bitwise identical (`PASS`, `N0`).
- **6-seed reference trajectory (`task/traj/frozen.json`, 40 steps, 4 compressed epochs, `k = 3.0`)**:
  - `eff_lr_step0`: mean `0.019900`, `sigma_seed = 7.98e-8`
  - `loss_early` (steps 10–20): mean `0.02875`, `sigma_seed = 0.05119`
  - `loss_late` (steps 25–40): mean `-0.15924`, `sigma_seed = 0.07139`
  - `grad_norm_late` (steps 25–40): mean `1.34670`, `sigma_seed = 0.29440`
  - `step_delta_norm_late` (steps 25–40): mean `0.09855`, `sigma_seed = 0.00295`
  - `param_shift_late` (steps 30–40): mean `3.14221`, `sigma_seed = 0.14745`
