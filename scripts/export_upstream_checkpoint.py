#!/usr/bin/env python3
"""
Export a checkpoint trained with NNUNET_NHWC=1 so it loads cleanly into an
unmodified upstream MIC-DKFZ/nnUNet PlainConvUNet predictor/validator.

Why this exists:
  NHWCConvNormReLU stores the exact same conv/norm parameters under `.conv.*`
  and `.norm.*` without duplicating the upstream Sequential alias keys
  (`*.all_modules.0.*`, `*.all_modules.1.*`, `decoder.encoder.*`).
  This script performs pure alias-key expansion with zero numerical change.
"""

import argparse
import shutil
from pathlib import Path

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import (
    load_checkpoint_file,
    save_checkpoint_file,
)


def expand_checkpoint_aliases(src_ckpt: Path, dst_ckpt: Path, copy_plan_meta: bool = False) -> int:
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    if copy_plan_meta:
        for fname in ("dataset.json", "plans.json", "dataset_fingerprint.json"):
            src_meta = src_ckpt.parent.parent / fname
            if src_meta.is_file():
                shutil.copy2(src_meta, dst_ckpt.parent.parent / fname)

    ckpt = load_checkpoint_file(str(src_ckpt), map_location="cpu")
    sd = dict(ckpt["network_weights"])

    extra = {}
    for k, v in list(sd.items()):
        if ".conv." in k:
            alias = k.replace(".conv.", ".all_modules.0.")
            if alias not in sd:
                extra[alias] = v.clone()
        elif ".norm." in k:
            alias = k.replace(".norm.", ".all_modules.1.")
            if alias not in sd:
                extra[alias] = v.clone()
    sd.update(extra)

    enc_extra = {}
    for k, v in list(sd.items()):
        if k.startswith("encoder."):
            alias = "decoder." + k
            if alias not in sd:
                enc_extra[alias] = v.clone()
    sd.update(enc_extra)

    ckpt["network_weights"] = sd
    save_checkpoint_file(ckpt, str(dst_ckpt))
    return len(sd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand NHWCConvNormReLU checkpoint alias keys for unmodified upstream nnU-Net inference."
    )
    parser.add_argument("src", type=Path, help="Input checkpoint (.safetensors or .pth)")
    parser.add_argument("dst", type=Path, help="Output upstream-compatible checkpoint")
    parser.add_argument(
        "--copy-plan-meta",
        action="store_true",
        help="Also copy dataset.json, plans.json, and dataset_fingerprint.json from parent folder",
    )
    args = parser.parse_args()

    total_keys = expand_checkpoint_aliases(args.src, args.dst, copy_plan_meta=args.copy_plan_meta)
    print(f"[OK] Exported upstream-compatible checkpoint ({total_keys} keys) -> {args.dst}")


if __name__ == "__main__":
    main()
