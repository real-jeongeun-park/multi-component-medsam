#!/usr/bin/env python3
"""
한 번의 추론으로 U-Net 예측 의사 마스크와 U-Net 원본 박스를 함께 생성한다.

- U-Net의 LAST 체크포인트를 사용한다.
- U와 V 데이터셋을 mode="image_only"로 불러온다.
  따라서 GT 마스크는 불러오지 않는다.
- Self-training에 사용할 전체 이진 예측 마스크를 저장한다.
- 동일한 예측 마스크에서 가장 큰 연결 성분을 추출하여
  MedSAM에 입력할 U-Net 원본 박스를 생성한다.
- 박스 정보는 별도 CSV 없이 manifest.csv 안에 함께 저장한다.
- 예측 마스크 또는 박스가 비어 있는 경우에도 manifest에 해당 이미지 행을 저장한다.
- 박스 좌표 형식: 0부터 시작하는 XYXY 형식이며,
  x_max와 y_max는 끝 픽셀을 포함하지 않는 좌표(exclusive)이다.

실행 명령:
  python teacher/generate/unet_pseudo_masks.py --p 1 --seed 0
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

NFS_PATH = Path("/nfs/team")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import SegDataset
from models.unet import PRED_THRESHOLD, build_model, predict_mask


def parse_args():
    ap = argparse.ArgumentParser(
        description="한 번의 추론으로 U-Net 예측 pseudo-mask와 박스를 함께 저장한다."
    )
    ap.add_argument("--p", type=int, required=True, choices=(1, 5, 10, 25))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument(
        "--mask_output_root",
        default=str(NFS_PATH / "pseudo_masks" / "unet"),
    )
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min_component_area", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def largest_component_box(binary_mask, min_area=1):
    """
    가장 큰 연결 성분(8-연결)의 박스 (x_min, y_min, x_max, y_max)를 돌려준다. 없으면 None.

    x_max, y_max는 끝 픽셀을 포함하지 않는(exclusive) 좌표다.
    넓이가 min_area보다 작은 성분은 무시한다.
    """
    mask = np.asarray(binary_mask, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask.shape}")

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # label 0은 배경이므로, 이것뿐이면 전경이 없는 것
    if n_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]                 # 배경(label 0)은 제외
    valid = np.flatnonzero(areas >= int(min_area))
    if len(valid) == 0:
        return None

    label = int(valid[np.argmax(areas[valid])] + 1)     # 가장 넓은 성분의 label
    x = int(stats[label, cv2.CC_STAT_LEFT])
    y = int(stats[label, cv2.CC_STAT_TOP])
    w = int(stats[label, cv2.CC_STAT_WIDTH])
    h = int(stats[label, cv2.CC_STAT_HEIGHT])
    return x, y, x + w, y + h


def load_model(checkpoint_path, device):
    """LAST 체크포인트를 읽어 (모델, meta, 체크포인트에 저장된 threshold)를 돌려준다."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"LAST checkpoint not found: {checkpoint_path}")

    # 우리 팀이 만든 체크포인트만 불러올 것 (weights_only=False)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model" not in ckpt or "meta" not in ckpt:
        raise KeyError("Checkpoint must contain 'model' and 'meta' entries.")

    meta = ckpt["meta"]
    if meta.get("checkpoint_type", "last") == "best":
        raise ValueError("BEST checkpoint supplied; this script requires LAST.")

    cfg = meta.get("cfg")
    if not isinstance(cfg, dict):
        raise ValueError("Checkpoint metadata does not contain a valid cfg dict.")

    cfg_threshold = float((cfg.get("eval") or {}).get("threshold", PRED_THRESHOLD))
    model = build_model(cfg.get("model") or {}, seed=None)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, meta, cfg_threshold


@torch.inference_mode()
def generate_split(
    model, split, p, seed, image_size, threshold, args, device,
    checkpoint_path, mask_dir
):
    """한 split(U 또는 V)의 모든 이미지를 추론해 마스크 PNG를 저장하고, 이미지별 결과 표(DataFrame)를 돌려준다."""
    if split == "U":
        ds = SegDataset(
            "P", seed=seed, p=p, role="U", mode="image_only",
            image_size=image_size
        )
    else:
        ds = SegDataset("V", mode="image_only", image_size=image_size)

    if len(ds) == 0:
        raise RuntimeError(f"{split} dataset is empty; check split manifest and p/seed.")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    rows = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        # 모델 출력 확률(sigmoid, 0~1)을 threshold 기준으로 0/1로 자른 마스크를 받는다
        _, pred_masks = predict_mask(model, images, threshold=threshold)
        pred_masks = pred_masks[:, 0].detach().cpu().numpy()
        ids = batch["image_id"]

        for image_id, pred in zip(ids, pred_masks):
            image_id = str(image_id)
            pred = (np.asarray(pred) > 0).astype(np.uint8)
            h, w = pred.shape
            mask_path = mask_dir / f"{image_id}.png"

            # 가장 큰 성분만이 아니라 전체 이진 예측을 저장한다.
            # PNG 값은 0(배경), 255(예측 전경). 임시 파일에 쓴 뒤 교체한다.
            mask_tmp = mask_path.with_suffix(".png.tmp")
            Image.fromarray(pred * 255, mode="L").save(mask_tmp, format="PNG")
            os.replace(mask_tmp, mask_path)

            # 같은 예측 마스크에서 가장 큰 성분의 박스를 뽑는다 (MedSAM 입력용)
            box = largest_component_box(pred, min_area=args.min_component_area)

            # 기본값은 "박스 없음"으로 두고, 박스가 있으면 아래에서 덮어쓴다
            row = {
                "image_id": image_id,
                "split": split,
                "p": int(p),
                "seed": int(seed),
                "checkpoint_path": str(checkpoint_path),
                "threshold": float(threshold),
                "image_width": int(w),
                "image_height": int(h),
                "mask_path": str(mask_path),
                "mask_status": "success" if int(pred.sum()) > 0 else "empty",
                "pred_pixel_count": int(pred.sum()),
                "box_status": "no_box",
                "failure_reason": "no_prediction",
                "x_min": np.nan,
                "y_min": np.nan,
                "x_max": np.nan,
                "y_max": np.nan,
                "box_coordinate_convention": "0-based XYXY; max exclusive",
            }

            if box is not None:
                x1, y1, x2, y2 = box
                row.update({
                    "box_status": "success",
                    "failure_reason": "",
                    "x_min": x1,
                    "y_min": y1,
                    "x_max": x2,
                    "y_max": y2,
                })
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch_size must be >=1 and num_workers must be >=0")
    if args.min_component_area < 1:
        raise ValueError("--min_component_area must be >= 1")

    checkpoint_path = (
        Path(args.checkpoint).expanduser()
        if args.checkpoint
        else NFS_PATH / "checkpoints" / f"unet_p{args.p:02d}" / f"seed{args.seed}.pt"
    ).resolve()

    model, meta, cfg_threshold = load_model(checkpoint_path, device)
    # threshold: U-Net 출력 확률(sigmoid, 0~1)을 0/1 마스크로 자르는 기준.
    # 저장되는 PNG(0/255)의 값과는 무관하다. 기본은 체크포인트에 저장된 eval.threshold.
    threshold = cfg_threshold if args.threshold is None else float(args.threshold)
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Invalid threshold: {threshold}")
    if args.threshold is not None and abs(threshold - cfg_threshold) > 1e-9:
        print(
            f"[WARNING] CLI threshold {threshold} differs from checkpoint config "
            f"threshold {cfg_threshold}."
        )

    image_size = int((meta.get("cfg", {}).get("data") or {}).get("image_size") or 0)
    if image_size <= 0:
        raise ValueError("Could not read data.image_size from checkpoint metadata.")
    if int(meta.get("p", -1)) != args.p or int(meta.get("seed", -1)) != args.seed:
        raise ValueError(
            f"Checkpoint mismatch: requested p={args.p}, seed={args.seed}; "
            f"checkpoint has p={meta.get('p')}, seed={meta.get('seed')}."
        )
    if str(meta.get("tag", "unet")) != "unet":
        raise ValueError(f"Expected tag='unet', got {meta.get('tag')!r}.")

    mask_base = Path(args.mask_output_root) / f"p{args.p:02d}_seed{args.seed}"
    mask_base.mkdir(parents=True, exist_ok=True)

    print(f"Checkpoint (LAST): {checkpoint_path}")
    print(f"Device={device}, image_size={image_size}, threshold={threshold}")
    print("GT access: disabled for both U and V.")
    print("Each inference pass saves the full prediction mask and derives its box.")

    # 추론을 시작하기 전에 U/V manifest 존재 여부를 모두 확인한다.
    # (U만 새로 쓰이고 V에서 실패하는 중간 상태를 막기 위함)
    manifest_paths = {s: mask_base / s / "manifest.csv" for s in ("U", "V")}
    existing = [p for p in manifest_paths.values() if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output already exists; use --overwrite to replace: "
            + ", ".join(map(str, existing))
        )

    for split in ("U", "V"):
        mask_dir = mask_base / split / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_paths[split]

        df = generate_split(
            model=model,
            split=split,
            p=args.p,
            seed=args.seed,
            image_size=image_size,
            threshold=threshold,
            args=args,
            device=device,
            checkpoint_path=checkpoint_path,
            mask_dir=mask_dir,
        )

        tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, manifest_path)

        n_mask = int((df["mask_status"] == "success").sum())
        n_box = int((df["box_status"] == "success").sum())
        print(
            f"[{split}] total={len(df)}, nonempty_masks={n_mask}, "
            f"boxes={n_box}, empty_predictions={len(df)-n_mask}"
        )
        print(f"  masks: {mask_dir}")
        print(f"  manifest (masks + boxes): {manifest_path}")


if __name__ == "__main__":
    main()
