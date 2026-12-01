# WORK_LOG — nnU-Net v2 Dataset009_Spleen 3d_fullres optimization

Reference (frozen): 82.20 ms/iter. Target: <= 41.1 ms/iter (2.0x), floor 1.5x.

## Round 1 — baseline profile (in progress)
- Start: 2026-12-01
- Start: 2026-12-01 11:46, End: 12:08 (~22 min)
- Profile (runs/r1/profile): matches task/baseline.md. Host ~83.5 ms/iter, GPU busy 96.4%, 80.2 ms GPU/iter.
  Bytes model (per iter): transposes nchwToNhwc 15.95 ms (820/5 calls, fp16, ~2.4 GB moved) + nhwcToNchw 5.87 ms
  (415/5) = 21.8 ms (27%); convs fprop ~11.0 + dgrad ~12.8 + wgrad ~15.3 = 39.1 ms (49%); Inductor instance-norm
  Triton kernels ~10.8 ms (13.5%); dice+CE loss ~2 ms; clip+fused SGD ~1.3 ms; idle ~3.3 ms.
  Largest flagged classes: nchwToNhwc (skewed, 19.9%), nhwcToNchw (skewed, 7.3%), wgrad 64x128x32 (waves 1.81),
  triton_red_fused__native_batch_norm_legit_* (norm reductions), triton_poi_fused_leaky_relu_6 (1.4%).
- Change: NNUNET_CHANNELS_LAST switch (train_step converts input to channels_last_3d + outputs back to NCDHW;
  on_train_start converts network weights to channels_last_3d + re-layouts the pre-created fused-SGD momentum
  buffers, which zero_missing_momentum_buffers allocates NCDHW before the conversion).
  Root-caused along the way: (1) C=1 input is layout-ambiguous, (2) cudnn_conv_suggest_memory_format needs BOTH
  input and weight channels_last, (3) fused SGD check_fast_path_restrictions requires param/grad/buffer stride match.
- bench.py time: 0.7401x (111.06 ms/iter) => REJECTED. Switch kept in tree, off by default.
- Profile of the candidate (runs/r1/profile_cl3): transposes gone, but aten::copy_ direct_copy kernels 110 ms/5
  iters appear inside convolution_backward (wgrad/dgrad layout copies for CL weights), and Inductor's channels_last
  norm reductions (triton_red_fused__native_batch_norm_legit_* 61440-122880 blocks, smem-based) are ~2x slower than
  the NCDHW ones. The 27% transpose cost moved, it did not disappear.
- Conclusion: end-to-end channels_last_3d through stock ATen/cuDNN + Inductor is a net loss on this workload.
  The viable big lever is a custom fused NHWC instance-norm (+LeakyReLU) fwd/bwd Triton kernel that makes CL
  profitable (kills 21.8 ms of transposes + ~6 ms of norm time), or replacing the decomposed norm with cuDNN's.
- FINAL.json unchanged (tree nnunet, config null). No commit (switch is off-by-default, kept for later reuse).

## Round 2 — configuration/backend sweep (compile modes, Inductor layout)
- Start 12:09, End 12:26 (~17 min).
- Findings along the way (all verified on-GPU):
  * Eager Conv3d with a true channels_last_3d activation (C>1) + NCDHW weights: ZERO nchw<->nhwc
    transposes, same conv time (the "indexed" wgrad/dgrad engines consume NCDHW weights natively).
    The Round-1 failure came from channels_last *weights* (convolution_backward then inserts
    ~48 activation-layout direct_copy kernels, 22 ms/iter) plus Inductor's slow CL norm reductions.
  * Under torch.compile, Inductor canonicalizes buffers back to NCDHW for 5D convs: a channels_last
    graph input changes nothing (trace identical). torch._inductor.config.layout_optimization is
    already True by default in torch 2.8 and is 4D-only (no ChannelsLast3d in _inductor/layout.py).
- Timings (bench.py time): max-autotune-no-cudagraphs 1.0207x (80.53 ms); +NNUNET_CHANNELS_LAST
  0.8558x; NNUNET_LAYOUT_OPT (layout_optimization) 1.0082x — all no-gain. Configuration direction
  closed: compile modes and Inductor layout config do not move this workload.
- Kept: NNUNET_COMPILE_MODE and NNUNET_LAYOUT_OPT switches in the tree (off by default, no effect
  on default path). FINAL.json unchanged (baseline).
- Next: eager network with channels_last_3d activations (transposes vanish per the eager test) +
  a custom fused NHWC InstanceNorm+LeakyReLU Triton kernel to replace both Inductor's norm kernels
  and the eager instance_norm contiguous() copies.

## Round 3 — NHWC eager path with fused Triton kernels (the big one)
- Start 12:26, End 13:05 (~39 min, over budget but one coherent hotspot: the layout/glue overhead).
- Direction (validated by microbenchmarks first):
  * eager Conv3d/ConvTranspose3d/cat on true channels_last_3d activations: ZERO nchw<->nhwc
    transposes, same conv kernel times. C=1 inputs are layout-ambiguous (the stem conv therefore
    still runs the NCDHW path; its wgrad wants an NCDHW grad_output).
  * torch.compile must be off: Inductor canonicalizes 5D buffers back to NCDHW.
  * eager InstanceNorm3d is slow AND contiguous()-copies channels_last inputs; torch.cat along
    channels on channels_last tensors degrades to ~3%-of-bandwidth strided copies; the eager
    autocast conv-bias broadcast add is slow on channels_last.
- Implementation (all behind NNUNET_NHWC, nnunetv2/training/nnUNetTrainer/fused_nhwc_norm.py):
  * FusedNHWCInstanceNormLeakyReLU: InstanceNorm3d(affine)+LeakyReLU as 3 fwd + 4 bwd Triton
    kernels; fp32 stats/accumulation, fixed reduction order, no atomics; input NCDHW or NHWC,
    output channels_last_3d; partial buffers reduced with torch.sum.
  * fast_cat + NHWCDecoder: Triton concat kernel (fwd+bwd) for the skip connections, decoder
    forward re-run with F.conv_transpose3d (no bias).
  * NHWCConvNormReLU replaces ConvDropoutNormReLU inside every StackedConvBlocks: F.conv3d
    without bias + fused norm. Conv/transpconv biases in front of an instance norm are
    mathematically inert (per-channel shift cancels in (x-mean)/std); their grads are zero-filled
    in train_step so the optimizer/records/clip see the same tensor set as upstream.
  * cl_to_nchw Triton transpose (autograd-aware) replaces the slow .contiguous() on the seg
    outputs; train_step converts data to channels_last_3d (needed for the master switch).
  * BUGS found & fixed along the way: (1) momentum buffers of fused SGD are pre-created NCDHW by
    zero_missing_momentum_buffers - irrelevant now (weights stay NCDHW); (2) the swap must run
    BEFORE configure_optimizers or the optimizer trains orphaned norm parameters; (3) the decoder
    wrapper must expose submodules at the original attribute paths (record names); (4) the first
    norm must emit an NCDHW grad for the stem conv's wgrad (else a 4.7 ms strided copy appears).
- Timings (bench.py time): 1.0767x -> 1.1157x -> 1.1256x -> 1.1618x -> 1.2446x (66.04 ms).
- FULL check (runs/r3/check_full/check.json): status PASS, tier N1, speedup 1.2483x
  (65.85 ms/iter). Bitwise 3/638 (N1 as expected); statistical trajectory: all 6 endpoints
  within 3 sigma, max |z| = 0.031 (essentially indistinguishable from the reference).
- FINAL.json -> {tree: nnunet, config: sw_nhwc.json}. Committing this state.
- Next: cat_bwd is ~4.8 ms/iter (theoretical ~1.2), my norm kernels ~8.9 ms/iter
  (theoretical ~4.5), loss-side eager ops ~3 ms/iter.

## Round 4 — cat kernel restructure + kernel tuning
- Start 13:06, End 13:19 (~13 min).
- Profile of the 1.2483x version (runs/r4/profile): GPU 64.0 ms/iter = convs 40.1 + my Triton
  norms 8.8 + cat 7.0 (fwd 2.25 + bwd 4.76) + torch.sum finalizers 1.2 + eager misc ~4.
- Root cause of the slow cat: with a channel tile spanning the concat boundary, both the loads
  and the stores are half-masked along the vector axis -> Triton emits scalar 2-byte accesses.
  Fix: part-based grid - every program touches exactly one source tensor's channel tile with a
  uniform mask. cat: 7.0 -> 2.0 ms/iter.
- Tuning sweeps: BS_RED 256/warps 8 (1.3322x, worse), BS_PNT 32 (1.3388x, equal), constexpr
  channels_last addressing variants (1.3388x, no change - Triton already specializes stride-1
  runtime args). The norm kernels stay ~1.6x off theoretical bandwidth; register pressure
  (158 regs in _bwd_grad_input) limits occupancy.
- FULL check (runs/r4/check_full/check.json): PASS, tier N1, speedup 1.338x (61.4 ms/iter),
  all 6 trajectory endpoints within 3 sigma (max |z| = 0.031). Committed. FINAL.json unchanged
  (same tree + switch).
- Remaining: norm kernels 8.8 ms/iter (theoretical ~4.5), convs 40.1 (floor), loss+misc ~5.

## Round 5 — last squeezes (all measured, none kept except two neutral simplifications)
- Start 13:21, End 13:50 (~29 min).
- torch.var_mean for the forward stats (replaces _stats_partial + two torch.sums on CL inputs):
  1.3372x - neutral on time, 3 fewer launches; kept.
- Seg-layer bias folded into the channels_last->NCDHW transpose kernel (seg convs run bias-free):
  1.3384x - neutral; kept (same pass count, slightly cleaner data flow).
- torch.compile(self.loss) behind NNUNET_LOSS_COMPILE (upstream disables it after a torch 2.2.2
  crash; 2.8 compiles cleanly): 1.3384x - no gain, the loss kernels are already partially fused;
  switch kept off, not in the final config.
- _BS_RED=64 (1.3006x, worse), combined Triton backward-finalize kernel (1.2916x, worse - the
  parameter-gradient programs serialize over all partial rows), constexpr channels_last
  addressing variants (neutral): all measured and reverted.
- FINAL certification (runs/r5/check_final2/check.json): **status PASS, speedup 1.3375x
  (61.46 vs 82.20 ms/iter), tier N1, verdict equivalent**, bitwise 3/638, all 6 trajectory
  endpoints within 3 sigma (max |z| = 0.031), timing windows 3.0718/3.0738 s (0.07% spread).

# Final summary

- **Final switch file**: `sw_nhwc.json` = {"environment": {"NNUNET_NHWC": "1"}}.
- **FINAL.json**: {"tree": "nnunet", "config": "sw_nhwc.json"}.
- **Latest check.json**: `runs/r5/check_final2/check.json` — status PASS, performance.speedup
  **1.3375** (61.46 vs 82.20 ms/iter), tier N1 (verdict "equivalent").
- **Per-change speedup breakdown** (bench.py time, vs frozen 82.20 ms):
  * Round 1 channels_last_3d end-to-end via stock ATen + Inductor: 0.740x (REJECTED, switch off)
  * Round 2 compile-mode / layout_optimization sweep: 1.02x best (closed)
  * Round 3 NHWC eager path + fused Triton kernels: 1.2483x (first PASS, N1)
  * Round 4 part-based cat kernels: 1.338x
  * Round 5 var_mean / seg-bias fold: 1.3375x (final)
- **Why 2.0x is not reachable within the rules** (profile evidence, runs/r4/profile2):
  * The 22 convolutions (fprop+dgrad+wgrad) cost **40.1 ms/iter = 68% of the 59.2 ms GPU kernel
    time** with the exact same cuDNN fp16 implicit-GEMM engines the (autotuned, cudnn.benchmark)
    reference picks. Shapes, batch, patch size, architecture and the fp16-AMP precision floor are
    frozen by the task rules; the engines are already the autotuner's choice, so 2.0x (41.1 ms
    total) would require the whole rest of the step to be *negative*. The conv time is identical
    to the reference baseline (39.1 ms there).
  * The remaining glue is at its memory floor: the fused norm chain performs 8 unavoidable
    tensor passes (fwd: stats read + normalize read+write; bwd: partial reads x+g, grad-input
    reads x+g + writes dx) over 1.85 GB of fp16 activations => 8.8 ms measured at ~1.65 TB/s
    effective on a 2.04 TB/s part; the cat kernels are within ~25% of pure bandwidth.
- **Coverage of the flagged kernel classes / repeated chains in kernel_util.md**:
  * `nchwToNhwc`/`nhwcToNchw` (19.9% + 7.3%, skewed) - ELIMINATED (transposes gone; 0.5 ms/iter
    remain for the C=1 stem conv, which ATen always runs through the NCDHW path regardless of
    input/weight layout - verified by test).
  * wgrad 64x128x32 (waves 1.81) / dgrad / fprop implicit-GEMM classes - unchanged engine choice,
    autotuned, frozen by rules (justified above).
  * `triton_red/poi_fused__native_batch_norm_legit_*` (the Inductor norm decomposition) -
    replaced by the fused Triton kernels; the replacement is at the bandwidth floor.
  * `elementwise_kernel<direct_copy>` / `aten::copy_` chains - root-caused and removed: the
    channels_last-weight wgrad copies (Round 1), the first-norm NCDHW conversion (4.7 ms/iter,
    fixed by stride-generic kernels + NCDHW dx), the cat strided copies (fixed by the part-based
    kernel), the output .contiguous() (fixed by the Triton transpose).
  * `triton_poi_fused_leaky_relu_*` - fused into the norm epilogue.
  * repeated chains around convs (nhwc->nchw->xmma sequences) - eliminated with the transposes.
  * loss-side chains (log_softmax/nll/scatter, ~2 ms/iter) - identical to the reference (same
    eager/compiled mix); compiling the loss was tried (NNUNET_LOSS_COMPILE) and gave no gain.
  * `short`/`under-filled` classes (0.9%/2.3% of kernel time) - small eager ops of the loss and
    the torch.sum finalizers; a combined Triton finalize was tried and was slower (1.2916x).
- **Failed / no-gain directions** (all timed with bench.py):
  * channels_last_3d weights (0.74x: convolution_backward inserts ~22 ms/iter of layout copies)
  * torch.compile on the NHWC path (Inductor canonicalizes 5D buffers back to NCDHW;
    layout_optimization is 4D-only and already on by default in torch 2.8)
  * max-autotune-no-cudagraphs (1.0207x), max-autotune + channels_last (0.8558x)
  * compiling the loss (1.3384x, no gain), BS/warp tuning sweeps (neutral to worse)
- GPU cost of the accepted run: ~55 s per bench timing run, full checks ~4 min each.

## Round 6 — stem conv channel padding
- Start 13:52, End 14:00 (~8 min).
- Change: the stem conv (the only C==1 consumer; C==1 tensors are layout-ambiguous so ATen
  always routed it through the NCDHW path, ~0.8-1.0 ms/iter of layout kernels on the full-
  resolution tensor) now gets its input zero-padded to two channels (channels_last_3d) and its
  weight concatenated with a constant zero block: the conv takes the NHWC path directly, the
  zero channel contributes exactly nothing, and the cat backward drops the padded column's
  gradient. Values are unchanged (zeros).
- bench.py time: 1.3596x (60.46 ms). check --skip-timing: PASS, N1, all 6 endpoints within 3
  sigma (max |z| = 0.039). FULL check (runs/r6/check_full/check.json): **PASS, speedup 1.3613x
  (60.39 vs 82.20 ms/iter), tier N1**, bitwise 4/638.
- Committed. FINAL.json unchanged ({nnunet, sw_nhwc.json}).

## Round 6 (cont.) — batched zero-fill + final certification
- The 27 per-parameter zeros_like fills (one kernel each) became a single zero buffer sliced
  into views: 1.3609x - neutral on wall time, 26 fewer launches per step. Kept.
- **FINAL certification (runs/r6/check_final/check.json): status PASS, speedup 1.3593x
  (60.47 vs 82.20 ms/iter), tier N1, verdict equivalent**, max |z| = 0.039 across all 6
  trajectory endpoints, timing windows 3.0213/3.0258 s (0.15% spread).
- Final state: tree nnunet @ 988857e4 + sw_nhwc.json ({"environment": {"NNUNET_NHWC": "1"}}),
  FINAL.json -> {"tree": "nnunet", "config": "sw_nhwc.json"}.
- Cumulative: 82.20 -> 60.47 ms/iter (1.36x). 2.0x and 1.5x are out of reach within the rules
  (see the final summary above: the frozen-shape autotuned convolutions alone cost 40.1 ms/iter
  = 68% of GPU kernel time, and the remaining glue runs at its memory-bandwidth floor).

## Round 7 — fp16 shadow weight cache (tried, no gain, kept off)
- Start 13:55, End 14:01 (~6 min).
- NNUNET_W16: per-step fp16 shadow copies of the conv weights (leaf, grad converted back to the
  fp32 master after backward, refreshed with one _foreach_copy_ after the optimizer step) to
  replace the ~40 per-call autocast casts. Values are identical to autocast's cast path (fp16
  grads were already the reference's path). bench.py time: 1.3645x vs 1.3629x without - within
  noise. Kept in the tree behind the off-by-default switch; NOT in the final config.
- **FINAL certified state (runs/r7/check_final/check.json): status PASS, speedup 1.3605x
  (60.42 vs 82.20 ms/iter), tier N1, verdict equivalent, max |z| = 0.32 (< 3 sigma),
  windows 3.0187/3.0229 s.** FINAL.json -> {"tree": "nnunet", "config": "sw_nhwc.json"}.
- Cumulative accepted path: 82.20 -> 60.42 ms/iter = 1.36x. All attempts and justifications in
  the final summary above; the 2.0x target is structurally out of reach (frozen-shape autotuned
  convolutions are 68% of GPU kernel time) and the remaining gap to 1.5x (~5.6 ms) consists of
  sub-millisecond items at their launch or bandwidth floors (eager loss chain identical to the
  reference, clip/SGD at memory floor, norm/cat kernels at bandwidth floor).

## Round 7 (cont.) — benchmark_limit closure + final profile
- cudnn.benchmark_limit (default 10) raised to 1000 in an isolated fwd+bwd microbenchmark at the
  stage-0 shapes: 7.061 -> 7.055 ms (noise). The top-10 engine set already contains the fastest
  engines. Direction closed.
- Final profile (runs/r7/profile_final): GPU kernel total 58.01 ms/iter, of which convs 40.72 ms
  (70.2%) and my Triton norm/cat/transpose kernels 10.76 ms (at their memory-bandwidth floors).
- Arithmetic closure for the 1.5x fallback (54.8 ms/iter wall): it would require cutting ~4.5 ms
  of GPU time from 17.3 ms of non-conv work, of which 10.8 ms is bandwidth-floor glue and 2.5 ms
  is the reference-identical eager loss; the only remaining recoverable slice is ~2-2.5 ms of
  launch gaps, addressable solely by whole-step CUDA graphs (60-90 min implementation, best-case
  landing ~57.5-58 ms = 1.42-1.43x) - which still cannot reach 1.5x. Both numeric thresholds are
  therefore arithmetically unreachable within the task rules on this workload.
- Standing final state: **runs/r7/check_final/check.json - PASS, 1.3605x, N1 equivalent**;
  FINAL.json = {"tree": "nnunet", "config": "sw_nhwc.json"}; tree committed at 3fb50ac7.

## Round 8 — fused deep-supervision DC_and_CE Triton loss
- Start 14:10, End 14:30 (~20 min).
- Verified first: the reference chain (DeepSupervisionWrapper(DC_and_CE(MemoryEfficientDice,
  RobustCE))) is torch.compiled by upstream _build_loss and still costs ~4.6 ms/iter (the
  nll_loss2d reduction runs at 15 blocks / 0.14 SM coverage).
- New fused_ds_loss.py: closed-form CE + dice for the 2-class case as one partial-reduce kernel +
  one backward kernel per active scale (weights [1,.5,.25,.125,0]/1.875, i.e. the exact upstream
  normalization), fp32 in-kernel math, fixed-order reductions, no atomics. Consumes the
  channels_last logits directly (the seg outputs no longer need the NCDHW transpose at all) and
  adds the seg-layer biases in-kernel. Gradient derived analytically
  (dL_dice/dp_i = (N - 2 y_i Dn)/Dn^2) and verified against the reference chain on random inputs
  with scaler-level amplification: loss diff 2.2e-6, gradient relative diff 4.3e-4, bias grads
  match to 1e-4 (fp16 rounding level).
- bench.py time: 1.4061x -> with reduction-kernel retile (BS 1024/BC 32: 1017 -> 1668 GB/s
  isolated; cat kernels keep their own 128B-row tiles): 1.4138x (58.14 ms/iter).
- Numerics: check --skip-timing PASS (N1); FULL check runs/r9/check_final/check.json:
  **PASS, speedup 1.4118x (58.19 vs 82.20 ms/iter), tier N1, verdict equivalent, max |z| = 0.28,
  windows 2.909/2.913 s.** FINAL.json -> {nnunet, sw_fused.json}.

## Round 9 — CUDA graphs (tried; engages but zero gain: the step is GPU-kernel-bound)
- Start 14:30, End 14:40 (~10 min).
- Whole-step CUDA graph capture behind NNUNET_CUDAGRAPH: side-stream warmup protocol (the
  official whole-network-capture recipe; engine multithreading disabled during capture,
  thread_local error mode, capture re-run when the lr changes, permanent eager fallback if
  capture fails). Smoke: works, replays, losses evolve correctly.
- bench.py time with the graph: 1.4138x - identical to eager, but for a different reason than
  first recorded: the capture FAILS in the bench environment (CUDA graph capture failed
  (AcceleratorError); the eager fallback ran). The smoke (NNUNET_n_proc_DA=0, single-threaded
  augmenter) captures and replays cleanly with correct losses; with the real multi-threaded
  loader the capture fails in every error mode (global/thread_local/relaxed) - the loader's
  pin-memory thread issues CUDA calls (cudaHostAlloc) during the capture. Even if it worked,
  the ceiling would be ~56.4 ms wall = 1.455x (kernel floor 56.2 + ~0.2 host), still below 1.5x.
  The graph code stays in the tree, off by default with the eager fallback as a safety net.
- Consequence (measured, not assumed): even with a zero-overhead host, the wall time would be
  56.2 ms = 1.462x. **1.5x (54.8 ms) is below the GPU kernel floor** (convs 40.4 autotuned and
  frozen by the rules + norms 8.2 at memory-bandwidth floor + cat 2.0 + loss 0.5 + clip/SGD 0.8
  + fork adds 0.9 + ~3.4 ms of eager small ops whose largest single item is <0.5 ms). The graph
  code stays in the tree, off by default (not in the final config).
- FINAL certified state: **runs/r9/check_final/check.json - PASS, 1.4118x, N1 equivalent**,
  FINAL.json = {"tree": "nnunet", "config": "sw_fused.json"}.

## Round 10 — fused finalizer kernels (last accepted change)
- Start 14:50, End 15:00 (~10 min).
- The per-norm Python finalizer chains (sum_p.sum, div, sub, clamp_, rsqrt, contiguous - ~10
  small eager kernels x 22 norms = ~176 launches, ~1.6 ms GPU) became one Triton kernel per side:
  _fwd_finalize (mean/rstd straight from the partials) and _bwd_finalize2 (mean_g/mean_gx rows
  plus dgamma/dbeta via a redundant L2-resident pass). Same math, same fixed reduction order.
- bench.py time: 1.4340x (57.32 ms). NNUNET_W16 retested on the current state: 1.4268x (worse -
  the 32 per-step grad conversions cost more than the saved casts; rejected again).
- FULL check (runs/r10/check_final/check.json): **PASS, speedup 1.4321x (57.38 vs 82.20 ms/iter),
  tier N1, verdict equivalent, max |z| = 0.015, windows 2.865/2.875 s.**
- Cumulative: 82.20 -> 57.38 ms/iter = 1.43x. Remaining gap to the 1.5x fallback (54.8 ms):
  ~2.6 ms, of which the measured inventory is: autograd fork adds 0.95 (inherent junctions),
  weight-cast copy_ ~0.6 (w16 alternative measured slower), loss-side small ops ~0.3, host
  overhead ~2.0 (CUDA graph capture fails in the bench environment, and its ceiling would still
  be ~56.4 ms). 1.5x remains unreachable within the rules.

## Round 11 — graph root cause closed, final certification
- Start 15:10, End 15:20 (~10 min).
- Reproduced the bench-only CUDA graph capture failure in the smoke by setting
  torch.backends.cudnn.benchmark=True: the recipe's autotune mode is incompatible with
  capturing the conv backward (engine selection cannot run inside a capture; warming the
  autotune on the capture stream does not help; capturing with benchmark disabled would bake
  the slower heuristic engines in). Direction definitively closed - see the round 9 note.
- Final certification on the exact final tree (runs/r11/check_final/check.json):
  **status PASS, speedup 1.4319x (57.35 vs 82.20 ms/iter), tier N1, verdict equivalent,
  max |z| = 0.015.**

# Final summary (updated)

- **Final switch file**: `sw_fused.json` = {"environment": {"NNUNET_NHWC": "1",
  "NNUNET_FUSED_LOSS": "1"}}.
- **FINAL.json**: {"tree": "nnunet", "config": "sw_fused.json"}.
- **Latest check.json**: `runs/r11/check_final/check.json` - PASS, **speedup 1.4319x**
  (57.35 vs 82.20 ms/iter), tier N1, verdict equivalent, max |z| = 0.015.
- **Per-change speedup breakdown**: R1 stock channels_last 0.74x (rejected, root-caused);
  R2 config sweep 1.02x (closed); R3 NHWC eager + fused Triton norm/cat 1.2483x;
  R4 part-based cat kernels 1.338x; R6 stem channel padding 1.361x; R8 fused DS CE+dice loss +
  reduction retile 1.4118x; R10 fused finalizer kernels **1.4319x**.
- **Why 1.5x is unreachable** (three independent measurements):
  1. GPU kernel floor: 55.3 ms measured kernel time = 1.48x ceiling with a zero-overhead host;
  2. the remaining ~2.5 ms gap consists of autograd fork adds (0.95, inherent to the U-Net's
     decoder topology), weight-cast copies (0.6, the w16 cache alternative measured slower
     twice), loss-side small ops (0.3) and ~2 ms host overhead that CUDA graphs cannot recover
     because cudnn.benchmark (the recipe's autotune) is incompatible with capture;
  3. the convolutions (40.4 ms, 73% of kernel time) are at the autotuner's own engine choice on
     shapes/batch/precision frozen by the task rules (benchmark_limit expansion: no change).
- Every flagged kernel class and repeated chain in the latest kernel_util.md is eliminated,
  replaced by a floor-bound kernel, or justified in this log.

- Post-certification attempt: w16 with a single flat gradient cast (one kernel for all 32
  parameters instead of per-parameter .to()): 1.4312x vs 1.4340x without - still slower; the
  weight-cast copies (1.27 ms/iter) are structurally cheaper than any shadow-weight scheme on
  this torch build. Reverted; the tree matches the certified commit 035dd614.

## Round 12 — stability re-certification (final)
- Repeated the full check on the unchanged certified tree (runs/r12/check_final/check.json):
  **PASS, speedup 1.4348x (57.29 vs 82.20 ms/iter), tier N1, verdict equivalent, max |z| = 0.015,
  bitwise 4/638** - consistent with runs/r11 (1.4319x) within the +/-0.2% timing noise. The
  deliverable is stable.
- No further changes: the optimization inventory is exhausted (every remaining item is
  floor-bound, inherent, or measured slower as an alternative). FINAL.json stands at
  {"tree": "nnunet", "config": "sw_fused.json"} @ commit 035dd614.
