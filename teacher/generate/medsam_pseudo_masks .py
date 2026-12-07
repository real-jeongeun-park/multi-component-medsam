#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
저장해 둔 U-Net manifest.csv의 박스 좌표로 MedSAM pseudo-mask를 생성한다.

처리 흐름:
  1. 이미지마다 U-Net manifest.csv에서 박스 좌표를 읽는다.
  2. MedSAM에 박스 프롬프트를 넣어 마스크를 만들고 PNG로 저장한다.
  3. 결과 목록을 manifest.csv로 저장한다.

U-Net manifest 위치 (--unet_manifest_root는 최상위 폴더):
  {unet_manifest_root}/p{p:02d}_seed{seed}/{split}/manifest.csv

실행 예:
  python teacher/generate/medsam_pseudo_masks.py --p 1 --seed 0 --split U

이 스크립트는 GT 마스크를 읽지 않는다. 이미지와 박스 좌표만 읽는다.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

NFS_PATH = Path("/nfs/team")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import SegDataset
from models.medsam.predictor import (
    WEIGHTS_PATH,
    THRESHOLD as MEDSAM_THRESHOLD,
    load_medsam,
    encode_image,
    predict_mask,
)

# manifest.csv에 저장할 열 목록 (이 순서대로 저장된다)
MANIFEST_COLUMNS = [
    "image_id",
    "image_path",
    "mask_path",
    "image_width",
    "image_height",
    "unet_manifest_path",
    "p",
    "seed",
    "split",
    "pseudo_mask_status",
    "failure_reason",
]


def parse_args():
    ap = argparse.ArgumentParser(
        description="저장된 U-Net manifest의 박스 좌표로 MedSAM pseudo-mask를 생성한다."
    )
    ap.add_argument("--split", required=True, choices=["U", "V"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--p", type=int, choices=[1, 5, 10, 25], required=True)

    # U-Net manifest가 들어 있는 최상위 폴더 (실제 파일은 p{p}_seed{seed}/{split}/manifest.csv)
    ap.add_argument(
        "--unet_manifest_root",
        default=str(NFS_PATH / "pseudo_masks" / "unet"),
    )

    ap.add_argument("--checkpoint", default=WEIGHTS_PATH)
    ap.add_argument("--threshold", type=float, default=MEDSAM_THRESHOLD)

    ap.add_argument(
        "--output_root",
        default=str(NFS_PATH / "pseudo_masks" / "medsam"),
    )
    ap.add_argument("--image_dir", default=str(PROJECT_ROOT / "data" / "images"))
    ap.add_argument("--image_ext", default=".jpg")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_images", type=int, default=None)  # 테스트용: 앞에서부터 이 개수만 처리
    return ap.parse_args()


def resolve_image_path(image_id, image_dir, image_ext):
    """프로젝트의 anon_id 이름 규칙으로 원본 이미지 경로를 만든다. 파일이 없으면 에러."""
    path = Path(image_dir) / f"{image_id}{image_ext}"
    if not path.is_file():
        raise FileNotFoundError(f"Original image not found: {path}")
    return path


def load_box_table(csv_path, split, p, seed):
    """U-Net manifest를 읽어 split/p/seed로 거른 뒤, image_id로 찾을 수 있게 정리해서 돌려준다."""
    df = pd.read_csv(csv_path)
    required = {"image_id", "x_min", "y_min", "x_max", "y_max"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"U-Net manifest is missing required columns: {sorted(missing)}")

    # CSV에 해당 열이 있을 때만 거른다
    if "split" in df.columns:
        df = df[df["split"].astype(str) == split].copy()
    if "p" in df.columns:
        df = df[pd.to_numeric(df["p"], errors="coerce") == p]
    if "seed" in df.columns:
        df = df[pd.to_numeric(df["seed"], errors="coerce") == seed]

    # 같은 image_id가 두 번 나오면 어느 박스를 쓸지 알 수 없으므로 중단
    if df["image_id"].duplicated().any():
        dup = df.loc[df["image_id"].duplicated(), "image_id"].astype(str).tolist()[:10]
        raise ValueError(f"Duplicate image_id values in filtered U-Net manifest: {dup}")

    # 박스 상태 열: U-Net manifest의 box_status, 없으면 일반적인 status
    status_col = "box_status" if "box_status" in df.columns else None
    if status_col is None and "status" in df.columns:
        status_col = "status"
    if status_col is None:
        raise ValueError("U-Net manifest must contain 'box_status' (or 'status').")

    return df.set_index(df["image_id"].astype(str), drop=False), status_col


def get_image_ids(split, p, seed, image_size):
    """프로젝트의 데이터셋 split을 기준으로 이미지 ID 목록을 만든다 (이 목록이 U/V 소속의 정답)."""
    if split == "U":
        ds = SegDataset(
            "P", seed=seed, p=p, role="U",
            mode="image_only", image_size=image_size,
        )
    else:
        ds = SegDataset("V", mode="image_only", image_size=image_size)
    return [str(x) for x in ds.ids]


def safe_box(row, width, height):
    """CSV 한 줄에서 박스를 꺼내 이미지 범위로 자른다. 쓸 수 없는 박스면 (None, 사유)를 돌려준다."""
    vals = [row.get(k, np.nan) for k in ("x_min", "y_min", "x_max", "y_max")]
    if any(pd.isna(v) for v in vals):
        return None, "invalid_box"
    x1, y1, x2, y2 = map(float, vals)
    # 좌표는 0부터 시작하는 XYXY 기하 좌표다. 반올림하지 않는다:
    # predictor.py가 실수 좌표를 받아 MedSAM의 1024 좌표계로 스케일한다.
    x1 = float(np.clip(x1, 0, width))
    x2 = float(np.clip(x2, 0, width))
    y1 = float(np.clip(y1, 0, height))
    y2 = float(np.clip(y2, 0, height))
    if not (x2 > x1 and y2 > y1):
        return None, "invalid_box"
    return [x1, y1, x2, y2], ""


def resolve_unet_manifest(args):
    """U-Net manifest 경로를 만든다: {unet_manifest_root}/p{p:02d}_seed{seed}/{split}/manifest.csv"""
    root = Path(args.unet_manifest_root).expanduser()
    path = root / f"p{args.p:02d}_seed{args.seed}" / args.split / "manifest.csv"
    return path.resolve()


def main():
    args = parse_args()

    if not (0.0 < args.threshold < 1.0):
        raise ValueError("--threshold must be between 0 and 1.")

    unet_manifest_path = resolve_unet_manifest(args)
    if not unet_manifest_path.is_file():
        raise FileNotFoundError(f"U-Net manifest not found: {unet_manifest_path}")

    # ---- 처리할 이미지 목록과 박스 표(U-Net manifest) 준비
    # mode='image_only'이면 데이터셋은 GT 없이 이미지만 돌려준다.
    # 데이터셋의 ids가 U/V 소속의 정답 목록이다.
    image_size = 512
    image_ids = get_image_ids(args.split, args.p, args.seed, image_size)
    boxes, status_col = load_box_table(
        unet_manifest_path, args.split, args.p, args.seed
    )

    if args.max_images is not None:
        image_ids = image_ids[:args.max_images]

    # ---- MedSAM 모델 준비
    device = torch.device(args.device)
    model = load_medsam(checkpoint=args.checkpoint, device=str(device))
    model.eval()

    # ---- 출력 폴더. 예: .../p01_seed0/U/
    #      masks/ = 최종 pseudo-mask, manifest.csv = 결과 목록
    run_name = f"p{args.p:02d}_seed{args.seed}"

    out_dir = Path(args.output_root) / run_name / args.split
    mask_dir = out_dir / "masks"
    manifest_path = out_dir / "manifest.csv"
    mask_dir.mkdir(parents=True, exist_ok=True)

    # 이미 만든 결과를 실수로 덮어쓰지 않도록 막는다
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}. Use --overwrite to replace."
        )

    # ---- 이미지별 처리. 결과는 rows에 쌓았다가 마지막에 manifest로 저장한다
    rows = []
    n_success = 0
    n_no_box = 0
    n_no_mask = 0

    for i, image_id in enumerate(image_ids, start=1):
        image_path = resolve_image_path(image_id, args.image_dir, args.image_ext)
        pseudo_path = mask_dir / f"{image_id}.png"
        # status 값의 의미
        #   success : pseudo-mask 저장됨
        #   no_mask : 박스가 없거나 쓸 수 없었고, 또는 MedSAM 예측이 비었거나 실패함
        #             (자세한 이유는 failure_reason: no_box / invalid_box / empty_mask / medsam_error)
        status = "no_mask"
        failure_reason = ""

        # 박스 표에 이 이미지가 없는 경우
        if image_id not in boxes.index:
            failure_reason = "no_box"
            n_no_box += 1
            image_width = image_height = image_size
        else:
            row = boxes.loc[image_id]
            box_status = str(row.get(status_col, "")).lower()

            # 박스 생성 단계에서 실패한 이미지 (박스 상태가 성공이 아님)
            if box_status not in ("success", "ok", "valid", "1", "true"):
                failure_reason = "no_box"
                n_no_box += 1
                image_width = image_size
                image_height = image_size
            else:
                # 이미지를 흑백으로 읽어 image_size x image_size로 리사이즈
                with Image.open(image_path) as im:
                    image = np.asarray(
                        im.convert("L").resize(
                            (image_size, image_size),
                            resample=Image.Resampling.BILINEAR,
                        )
                    )

                image_height, image_width = image.shape[:2]

                box, box_error = safe_box(row, image_width, image_height)

                # 박스 값이 비었거나 좌표가 뒤집힌 경우
                if box is None:
                    failure_reason = box_error
                    n_no_box += 1

                else:
                    try:
                        # -----------------------------------------
                        # 1. MedSAM 추론
                        # -----------------------------------------
                        embedding, image_hw = encode_image(model, image)

                        pred = predict_mask(
                            model,
                            embedding,
                            box,
                            image_hw,
                            threshold=float(args.threshold),
                        )

                        # -----------------------------------------
                        # 2. 예측 검사 후 저장
                        # -----------------------------------------
                        pred = np.asarray(pred, dtype=np.uint8)

                        if pred.shape != (image_height, image_width):
                            raise ValueError(
                                f"Unexpected MedSAM mask shape {pred.shape}; "
                                f"expected {(image_height, image_width)}"
                            )

                        if not np.isin(pred, [0, 1]).all():
                            raise ValueError("MedSAM output is not a binary 0/1 mask.")

                        # 예측이 전부 0이면 pseudo-mask로 쓸 수 없다
                        if int(pred.sum()) == 0:
                            failure_reason = "empty_mask"
                            n_no_mask += 1

                        else:
                            # 임시 파일에 먼저 저장한 뒤 교체한다 (도중에 끊겨도 깨진 파일이 남지 않음)
                            tmp_path = pseudo_path.with_suffix(".png.tmp")

                            Image.fromarray(pred * 255, mode="L").save(
                                tmp_path, format="PNG"
                            )

                            os.replace(tmp_path, pseudo_path)
                            status = "success"
                            n_success += 1

                    # MedSAM 단계에서 예외가 나면 기록만 하고 다음 이미지로 넘어간다
                    except Exception as exc:
                        failure_reason = "medsam_error"
                        n_no_mask += 1

                        print(
                            f"[WARN] {image_id}: MedSAM failed: "
                            f"{type(exc).__name__}: {exc}"
                        )

        # ---- manifest 한 줄 기록
        rows.append({
            "image_id": image_id,
            "image_path": str(image_path),
            "mask_path": str(pseudo_path) if status == "success" else "",
            "image_width": int(image_width),
            "image_height": int(image_height),
            "unet_manifest_path": str(unet_manifest_path),
            "p": args.p,
            "seed": args.seed,
            "split": args.split,
            "pseudo_mask_status": status,
            "failure_reason": failure_reason,
        })

        # 50장마다, 그리고 마지막에 진행 상황 출력
        if i % 50 == 0 or i == len(image_ids):
            print(f"[{i}/{len(image_ids)}] success={n_success}, no_box={n_no_box}, no_mask={n_no_mask}")

    # ---- manifest 저장 (임시 파일에 먼저 쓴 뒤 교체)
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    tmp_manifest = manifest_path.with_suffix(".csv.tmp")
    manifest.to_csv(tmp_manifest, index=False)
    os.replace(tmp_manifest, manifest_path)

    # ---- 최종 요약 출력
    print("\nDone.")
    print(f"Images: {len(manifest)}")
    print(f"Successful masks: {n_success}")
    print(f"No box: {n_no_box}")
    print(f"No mask / MedSAM error: {n_no_mask}")
    print(f"Manifest: {manifest_path}")
    print(f"Masks: {mask_dir}")


if __name__ == "__main__":
    main()
