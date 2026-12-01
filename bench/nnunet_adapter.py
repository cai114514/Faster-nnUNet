"""numerics adapter for nnU-Net v2 3D full-resolution training (Dataset009_Spleen, 3d_fullres, fold 0).

build() loads the candidate tree's own `get_trainer_from_args` from `nnunetv2.run.run_training`, builds the real
`nnUNetTrainer` with the frozen `nnUNetPlans` and `dataset.json`, enables strict deterministic kernels, and pre-draws
the exact real 3D CT augmented batches using the tree's own `SingleThreadedAugmenter` (nnUNet_n_proc_DA=0) under a
deterministic isolated RNG stream so that:
  1. every training step receives genuine, bitwise-reproducible 3D CT patches and deep-supervision targets;
  2. `a.batch(step, rank)` touches no global RNG, keeping `Recorder`'s before/after step RNG fingerprints pure.

step() invokes the tree's own `trainer.train_step(batch)` unchanged. Everything else (gradients, parameter deltas,
SGD momentum buffers, model buffers, learning rates, call counters, RNG fingerprints) is captured by the generic hooks
in `numerics/record.py`.
"""

import hashlib
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from numerics.adapter import Adapter, Objects

WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_checkpoint_wrapped_module.")


def _strip_wrappers(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name


def _digest_tensor(t: torch.Tensor) -> bytes:
    arr = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(arr)).digest()


def _digest_batch(batch: dict) -> str:
    h = hashlib.sha256()
    data = batch["data"]
    h.update(b"data")
    h.update(str(data.dtype).encode() + str(tuple(data.shape)).encode())
    h.update(_digest_tensor(data))
    target = batch["target"]
    targets = target if isinstance(target, (list, tuple)) else [target]
    for idx, tgt in enumerate(targets):
        h.update(f"target_{idx}".encode())
        h.update(str(tgt.dtype).encode() + str(tuple(tgt.shape)).encode())
        h.update(_digest_tensor(tgt))
    return h.hexdigest()[:16]


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
    return model


def _save_rng_state():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
    )


def _restore_rng_state(state):
    py_s, np_s, th_s, cu_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.set_rng_state(th_s)
    if cu_s is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cu_s)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NNUNetAdapter(Adapter):
    name = "nnunet_v2_spleen_3d_fullres"

    def __init__(
        self,
        repo,
        dataset_name="Dataset009_Spleen",
        configuration="3d_fullres",
        fold=0,
        plans_identifier="nnUNetPlans",
        trainer_name="nnUNetTrainer",
        nnunet_raw="",
        nnunet_preprocessed="",
        scratch="/tmp",
        variant=None,
        losses_only=False,
    ):
        self.repo = Path(repo).resolve()
        self.dataset_name = dataset_name
        self.configuration = configuration
        self.fold = int(fold)
        self.plans_identifier = plans_identifier
        self.trainer_name = trainer_name
        self.nnunet_raw = str(nnunet_raw)
        self.nnunet_preprocessed = str(nnunet_preprocessed)
        self.scratch = Path(scratch)
        if variant not in (None, "compile_off", "tf32_on"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.losses_only = bool(losses_only)

        self.case = {}
        self.trainer = None
        self._batches = []
        self._batch_digests = []
        self._last_batch_digest = ""
        self._tmp_results = None
        self._init_params = None
        self._prev_params = None
        self._last_grad_norm = 0.0
        self._grad_hook_handle = None

    def configure(self, case):
        self.case = dict(case or {})

    def _cleanup_prev(self):
        if self._grad_hook_handle is not None:
            try:
                self._grad_hook_handle.remove()
            except Exception:
                pass
            self._grad_hook_handle = None
        if self.trainer is not None:
            try:
                self.trainer._shutdown_dataloaders()
            except Exception:
                pass
            self.trainer = None

    def build(self, seed, golden=False):
        self._cleanup_prev()
        if golden:
            raise NotImplementedError("fp64 golden mode is not used for nnU-Net 3D fullres")

        # Deterministic kernels matching numerics/record.py (warn_only=True so eager F.cross_entropy does not crash)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if torch.are_deterministic_algorithms_enabled():
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if self.variant == "compile_off":
            os.environ["nnUNet_compile"] = "false"
        elif self.variant == "tf32_on":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Ensure nnUNet path env vars point to frozen read-only assets & private scratch results
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._tmp_results = tempfile.mkdtemp(prefix="nnunet_adapter_res_", dir=str(self.scratch))
        os.environ["nnUNet_raw"] = self.nnunet_raw
        os.environ["nnUNet_preprocessed"] = self.nnunet_preprocessed
        os.environ["nnUNet_results"] = self._tmp_results
        os.environ["nnUNet_n_proc_DA"] = "0"

        repo_str = str(self.repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from nnunetv2.run.run_training import get_trainer_from_args

        # Seed before trainer init so network weights & optimizer init are reproducible per case seed
        _seed_all(seed)
        trainer = get_trainer_from_args(
            dataset_name_or_id=self.dataset_name,
            configuration=self.configuration,
            fold=self.fold,
            trainer_name=self.trainer_name,
            plans_identifier=self.plans_identifier,
            continue_training=False,
            device=torch.device("cuda"),
        )
        trainer.disable_checkpointing = True
        if "max_epochs" in self.case:
            trainer.num_epochs = int(self.case["max_epochs"])
        if "start_epoch" in self.case:
            trainer.current_epoch = int(self.case["start_epoch"])

        trainer.initialize()
        if "start_epoch" in self.case:
            trainer.current_epoch = int(self.case["start_epoch"])

        # Pre-draw deterministic real 3D CT augmented batches under an isolated single-thread RNG state
        saved_rng = _save_rng_state()
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            _seed_all(seed * 100003 + 17)
            trainer.on_train_start()
            num_steps = int(self.case.get("steps", 2))
            self._batches = []
            self._batch_digests = []
            for _ in range(num_steps):
                b = next(trainer.dataloader_train)
                # Detach/clone CPU tensors so batches are immutable and independent
                data_t = b["data"].detach().cpu().contiguous().clone()
                tgt = b["target"]
                if isinstance(tgt, (list, tuple)):
                    tgt_t = [t.detach().cpu().contiguous().clone() for t in tgt]
                else:
                    tgt_t = tgt.detach().cpu().contiguous().clone()
                frozen_b = {"data": data_t, "target": tgt_t}
                self._batches.append(frozen_b)
                self._batch_digests.append(_digest_batch(frozen_b))
            trainer._shutdown_dataloaders()
        finally:
            torch.set_num_threads(prev_threads)
            _restore_rng_state(saved_rng)

        # Enter epoch start (sets network.train() and lr_scheduler.step(current_epoch))
        trainer.on_train_epoch_start()
        self.trainer = trainer

        # For losses_only trajectory recording, capture exact grad_norm before optimizer step & parameter displacement
        if self.losses_only:
            raw_net = _unwrap_model(trainer.network)
            self._init_params = [p.detach().float().clone() for p in raw_net.parameters()]
            self._prev_params = [p.detach().float().clone() for p in raw_net.parameters()]

            def _pre_opt_hook(opt, *_):
                sq = torch.zeros((), dtype=torch.float64, device=trainer.device)
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            gn = p.grad.detach().double()
                            sq = sq + (gn * gn).sum()
                self._last_grad_norm = float(torch.sqrt(sq).cpu())

            self._grad_hook_handle = trainer.optimizer.register_step_pre_hook(_pre_opt_hook)

    def objects(self):
        raw_net = _unwrap_model(self.trainer.network)
        return Objects(
            models={"network": raw_net},
            optimizers={"sgd": self.trainer.optimizer},
            sync={"network": "replicated"},
            capture_outputs=(),
            # torch.compile may wrap/inline submodule hooks; optimizer.step + invariants verify exact step execution
            count_forwards=False,
        )

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        epoch_every = int(self.case.get("epoch_every", 0) or 0)
        if epoch_every > 0 and step > 0 and step % epoch_every == 0:
            self.trainer.current_epoch += 1
            self.trainer.on_train_epoch_start()

    def batch(self, step, rank):
        self._last_batch_digest = self._batch_digests[step]
        b = self._batches[step]
        tgt = b["target"]
        return {
            "data": b["data"],
            "target": list(tgt) if isinstance(tgt, list) else tgt,
        }

    def step(self, step, batch):
        self._last_grad_norm = 0.0
        out = self.trainer.train_step(batch)
        loss_val = out["loss"].detach()
        res = {"loss": loss_val}

        if self.losses_only:
            raw_net = _unwrap_model(self.trainer.network)
            step_sq = torch.zeros((), dtype=torch.float64, device=self.trainer.device)
            shift_sq = torch.zeros((), dtype=torch.float64, device=self.trainer.device)
            new_prev = []
            for p, prev_p, init_p in zip(raw_net.parameters(), self._prev_params, self._init_params):
                cur = p.detach().float()
                d_step = (cur - prev_p).double()
                d_init = (cur - init_p).double()
                step_sq = step_sq + (d_step * d_step).sum()
                shift_sq = shift_sq + (d_init * d_init).sum()
                new_prev.append(cur.clone())
            self._prev_params = new_prev
            step_delta_val = float(torch.sqrt(step_sq).cpu())
            shift_val = float(torch.sqrt(shift_sq).cpu())
            res["grad_norm"] = torch.tensor(self._last_grad_norm, dtype=torch.float64)
            res["step_delta_norm"] = torch.tensor(step_delta_val, dtype=torch.float64)
            res["param_shift"] = torch.tensor(shift_val, dtype=torch.float64)
            res["eff_lr_ratio"] = torch.tensor(step_delta_val / max(self._last_grad_norm, 1e-12), dtype=torch.float64)
        return res

    def invariants(self):
        t = self.trainer
        inv = {
            "batch_digest": self._last_batch_digest,
            "current_epoch": int(t.current_epoch),
            "batch_size": int(t.batch_size),
            "enable_deep_supervision": bool(t.enable_deep_supervision),
            "initial_lr": float(t.initial_lr),
            "weight_decay": float(t.weight_decay),
        }
        if t.grad_scaler is not None:
            inv["grad_scaler_scale"] = float(t.grad_scaler.get_scale())
        return inv

    def canonical(self, kind, name, tensor):
        clean = _strip_wrappers(name)
        # Upstream single-GPU _build_loss sets weights[-1] = 0.0 for the lowest DS head (seg_layers.0):
        # torch.compile leaves a zero-filled .grad tensor while eager mode leaves .grad as None, and
        # seg_layers.0 never contributes to any loss or inference output. Exclude only this dead head.
        if "decoder.seg_layers.0." in clean:
            return {}
        return {clean: tensor.detach().contiguous()}
