#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
원본 이미지 위에 마스크의 윤곽선을 겹쳐 그려 비교용 이미지를 저장한다.

- 이미지마다 마스크의 윤곽선을 서로 다른 색으로 그린다.
- --num_colors로 그릴 윤곽선 개수를 고른다.
    3 : GT, U-Net, MedSAM
    4 : GT, U-Net, MedSAM, MedSAM-multi   (기본값)
- 마스크 폴더 경로는 --p, --seed, --split (4일 때는 --min_component_ratio,
  --box_expand_ratio도)로부터 자동으로 만들어진다. 경로를 직접 적을 필요가 없다.

윤곽선 색:
  GT           : 빨강
  U-Net        : 파랑
  MedSAM       : 초록
  MedSAM-multi : 노랑   (--num_colors 4일 때만)

마스크 폴더 (각 폴더 안의 masks/{image_id}.png 를 읽는다. medsam-multi는 --num_colors 4일 때만 쓴다):
  unet         : {root}/unet/p{p:02d}_seed{seed}/{split}
  medsam       : {root}/medsam/p{p:02d}_seed{seed}/{split}
  medsam-multi : {root}/medsam_multi/p{p:02d}_seed{seed}/r{min_component_ratio:g}_m{box_expand_ratio:g}/{split}

이미지 목록:
  split_manifest.csv에서 가져온다.
  V : split 열이 V인 행
  U : split 열이 P이고, role_seed{seed}_p{p} 열이 U인 행

출력 폴더 기본값 (--output_dir로 바꿀 수 있다):
  4색 : /nfs/team/visualization/4color/p{p:02d}_seed{seed}/r{r:g}_m{m:g}/{split}/
  3색 : /nfs/team/visualization/3color/p{p:02d}_seed{seed}/{split}/
        (3색은 r, m을 쓰지 않으므로 r_m 폴더가 없다)

실행 예시:
  # 4색: GT, U-Net, MedSAM, MedSAM-multi
  python visualize_four_pseudo_masks.py \
      --num_colors 4 --p 10 --seed 1 --split V \
      --min_component_ratio 0.05 --box_expand_ratio 0.3

  # 3색: GT, U-Net, MedSAM
  python teacher/visualize_four_pseudo_masks.py --num_colors 3 --p 10 --seed 1 --split V
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


IMAGE_SIZE = (512, 512)
GT_THRESHOLD = 248          # GT에서 이 값 이상인 픽셀만 전경으로 본다
CONTOUR_THICKNESS = 1

# OpenCV BGR 색상
COLORS = {
    "medsam": (0, 255, 0),          # 초록
    "medsam-multi": (0, 255, 255),  # 노랑
    "gt": (0, 0, 255),              # 빨강
    "unet": (255, 0, 0),            # 파랑
}

COLOR_NAMES = {
    "medsam": "green",
    "medsam-multi": "yellow",
    "gt": "red",
    "unet": "blue",
}

# 그리는 순서 (뒤에 그린 윤곽선이 위에 보인다)
DRAW_ORDER = ("medsam", "medsam-multi", "gt", "unet")
LABELS = {
    "medsam": "MedSAM",
    "medsam-multi": "MedSAM-multi",
    "gt": "GT",
    "unet": "U-Net",
}


def active_methods(num_colors):
    """--num_colors에 따라 그릴 방법 목록을 그리는 순서대로 돌려준다."""
    if num_colors == 3:
        return tuple(n for n in DRAW_ORDER if n != "medsam-multi")
    return DRAW_ORDER


# ============================================================
# 1. 인자와 경로
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser(
        description="GT, U-Net, MedSAM, MedSAM-multi 윤곽선을 원본 위에 겹쳐 저장한다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "--num_colors",
        type=int,
        default=4,
        choices=(3, 4),
        help="3: GT, U-Net, MedSAM / 4: 여기에 MedSAM-multi 추가 (기본 4)",
    )
    ap.add_argument("--p", type=int, required=True, choices=(1, 5, 10, 25))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", default="V", choices=("U", "V"))
    ap.add_argument(
        "--min_component_ratio", type=float, default=None,
        help="--num_colors 4일 때 필요 (medsam-multi 경로에 쓰인다).",
    )
    ap.add_argument(
        "--box_expand_ratio", type=float, default=None,
        help="--num_colors 4일 때 필요 (medsam-multi 경로에 쓰인다).",
    )

    ap.add_argument("--pseudo_root", default="/nfs/team/pseudo_masks")
    ap.add_argument(
        "--manifest_path",
        default="/workspace/project/configs/split_manifest.csv",
    )
    ap.add_argument("--image_dir", default="/workspace/project/data/images")
    ap.add_argument("--gt_dir", default="/workspace/project/data/masks")
    ap.add_argument(
        "--output_dir",
        default=None,
        help="생략하면 /nfs/team/visualization/{num_colors}color/"
             "p{p}_seed{seed}[/r{r}_m{m}]/{split} 로 정해진다 (r_m은 4색일 때만).",
    )
    a = ap.parse_args()

    if a.num_colors == 4:
        for need in ("min_component_ratio", "box_expand_ratio"):
            if getattr(a, need) is None:
                ap.error(f"--num_colors 4에서는 --{need}가 필요합니다.")
    for ratio_name in ("min_component_ratio", "box_expand_ratio"):
        v = getattr(a, ratio_name)
        if v is not None and v < 0:
            ap.error(f"--{ratio_name}는 0 이상이어야 합니다.")

    if a.output_dir is None:
        base = (
            Path("/nfs/team/visualization")
            / f"{a.num_colors}color"
            / f"p{a.p:02d}_seed{a.seed}"
        )
        if a.num_colors == 4:
            base = base / f"r{a.min_component_ratio:g}_m{a.box_expand_ratio:g}"
        a.output_dir = str(base / a.split)
    return a


def resolve_mask_dir(name, a):
    """방법 이름과 인자로 마스크 PNG가 들어 있는 폴더(.../{split}/masks)를 만든다."""
    root = Path(a.pseudo_root).expanduser()
    run = f"p{a.p:02d}_seed{a.seed}"

    if name == "unet":
        base = root / "unet" / run / a.split
    elif name == "medsam":
        base = root / "medsam" / run / a.split
    elif name == "medsam-multi":
        param = f"r{a.min_component_ratio:g}_m{a.box_expand_ratio:g}"
        base = root / "medsam_multi" / run / param / a.split
    else:
        raise ValueError(f"Unknown method name: {name}")

    return (base / "masks").resolve()


# ============================================================
# 2. 이미지 / 마스크 로드
# ============================================================

def load_original_image(image_dir, image_id):
    for ext in (".jpg", ".png"):
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                return None
            return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return None


def load_binary_mask(path, threshold_ge=None):
    """
    마스크 PNG를 읽어 IMAGE_SIZE의 0/1 배열로 돌려준다. 없으면 None.

    threshold_ge가 있으면 그 값 이상을 전경으로, 없으면 0보다 큰 값을 전경으로 본다.
    """
    if not path.exists():
        return None

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    if threshold_ge is None:
        binary = (mask > 0).astype(np.uint8)
    else:
        binary = (mask >= threshold_ge).astype(np.uint8)

    return cv2.resize(binary, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)


def draw_contour(image, mask, color, thickness=1):
    if mask is None:
        return image

    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(
        image,
        contours,
        contourIdx=-1,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    return image


# ============================================================
# 3. 이미지 목록
# ============================================================

def load_image_ids(a):
    """split_manifest.csv에서 이번 split에 속한 image_id(anon_id) 목록을 만든다."""
    df = pd.read_csv(a.manifest_path)
    split_col = df["split"].astype(str).str.strip()

    if a.split == "V":
        df = df[split_col == "V"]
    else:
        role_candidates = (
            f"role_seed{a.seed}_p{a.p}",
            f"role_seed{a.seed}_p{a.p:02d}",
        )
        role_col = next((c for c in role_candidates if c in df.columns), None)
        if role_col is None:
            role_cols = [c for c in df.columns if c.startswith("role_")]
            raise ValueError(
                f"split_manifest에 {list(role_candidates)} 열이 없습니다. "
                f"있는 role 열: {role_cols}"
            )
        df = df[(split_col == "P") & (df[role_col].astype(str).str.strip() == "U")]

    return df["anon_id"].astype(str).drop_duplicates().tolist()


# ============================================================
# 4. 메인
# ============================================================

def main():
    a = parse_args()

    image_dir = Path(a.image_dir)
    gt_dir = Path(a.gt_dir)
    output_dir = Path(a.output_dir)

    methods = active_methods(a.num_colors)
    mask_dirs = {
        name: resolve_mask_dir(name, a)
        for name in methods if name != "gt"
    }

    # 폴더가 아예 없으면 모든 이미지가 SKIP되므로, 시작 전에 알려 준다
    for name, d in mask_dirs.items():
        if not d.is_dir():
            raise FileNotFoundError(f"{LABELS[name]} mask dir not found: {d}")

    image_ids = load_image_ids(a)
    if not image_ids:
        raise RuntimeError("처리할 이미지가 없습니다. split_manifest와 --split을 확인하세요.")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Mask dirs:")
    for name, d in mask_dirs.items():
        print(f"  {LABELS[name]:13s}: {d}")
    print(f"  {'GT':13s}: {gt_dir}")
    print(f"Output dir: {output_dir}")
    print(
        f"Colors ({a.num_colors}): "
        + ", ".join(f"{LABELS[n]}={COLOR_NAMES[n]}" for n in methods)
    )

    results, errors = [], []

    for image_id in image_ids:
        image = load_original_image(image_dir, image_id)
        if image is None:
            print(f"[SKIP] Image not found: {image_id}")
            errors.append({"image_id": image_id, "error": "Image not found"})
            continue

        masks = {}
        for name in methods:
            if name == "gt":
                masks[name] = load_binary_mask(
                    gt_dir / f"{image_id}.png", threshold_ge=GT_THRESHOLD
                )
            else:
                masks[name] = load_binary_mask(mask_dirs[name] / f"{image_id}.png")

        missing = [LABELS[n] for n in methods if masks[n] is None]
        if missing:
            print(f"[SKIP] {image_id}: Missing masks = {', '.join(missing)}")
            errors.append({
                "image_id": image_id,
                "error": f"Missing masks: {', '.join(missing)}",
            })
            continue

        visualization = image.copy()
        for name in methods:
            visualization = draw_contour(
                visualization, masks[name], COLORS[name],
                thickness=CONTOUR_THICKNESS,
            )

        output_path = output_dir / f"{image_id}.png"
        cv2.imwrite(str(output_path), visualization)
        results.append({"image_id": image_id, "output_path": str(output_path)})

    # ---- 결과 요약
    print("\n" + "=" * 60)
    print("Contour Visualization Complete")
    print("=" * 60)
    print(f"Total images : {len(image_ids)}")
    print(f"Saved images : {len(results)}")
    print(f"Skipped      : {len(errors)}")
    print(f"Output dir   : {output_dir}")

    if errors:
        error_df = pd.DataFrame(errors)
        error_df.to_csv(output_dir / "visualization_errors.csv", index=False)
        print("\nError summary:")
        print(error_df["error"].value_counts().to_string())


if __name__ == "__main__":
    main()
