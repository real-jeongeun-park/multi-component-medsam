#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
두 가지 pseudo-mask 생성 방법(A, B)을 V(또는 U) 데이터의 GT 마스크와 비교 평가한다.

- 이미지마다 방법 A와 방법 B의 pseudo-mask를 GT와 비교해 Dice, IoU, HD95를 계산한다.
- 결과는 이미지별 CSV와 요약(summary) CSV로 저장한다.
- 열 이름과 출력 파일 이름에는 --names로 준 이름이 그대로 쓰인다.
  delta_* 열은 항상 "B - A"이다.

비교할 수 있는 방법 이름(--names)과 manifest 위치:
  /nfs/team/pseudo_masks 아래에서, 이름과 인자(p, seed, 박스 확장 비율 등)에 따라
  경로가 자동으로 정해진다. manifest 경로를 직접 적을 필요가 없다.

  unet         : {root}/unet/p{p:02d}_seed{seed}/{split}/manifest.csv
  medsam       : {root}/medsam/p{p:02d}_seed{seed}/{split}/manifest.csv
  medsam-multi : {root}/medsam_multi/p{p:02d}_seed{seed}/r{min_component_ratio:g}_m{box_expand_ratio:g}/{split}/manifest.csv

이름별로 꼭 필요한 인자:
  unet         : --p, --seed
  medsam       : --p, --seed
  medsam-multi : --p, --seed, --box_expand_ratio, --min_component_ratio

--fill_missing을 쓰면, 예측 마스크가 없는 이미지는 512x512 전부 배경(0)인 마스크로 대체한다.
manifest 안의 상대 경로는 현재 작업 폴더에서 먼저 찾고, 없으면 manifest가 있는 폴더 기준으로 찾는다.
manifest의 마스크 경로 열은 mask_path만 사용한다. (mask_path 열이 없으면 에러)

실행 예시:
  # MedSAM(기본) vs MedSAM-multi, V 데이터, p=10, seed=1
  python teacher/compare_with_gt_masks.py \
      --names medsam medsam-multi \
      --p 10 --seed 1 \
      --min_component_ratio 0.05 --box_expand_ratio 0.3 \
      --fill_missing

"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt


ZERO_MASK_SHAPE = (512, 512)
PATH_COLUMN = "mask_path"

SUPPORTED_METHODS = {
    "unet": (),
    "medsam": (),
    "medsam-multi": ("box_expand_ratio", "min_component_ratio"),
}

def parse_args():
    p = argparse.ArgumentParser(
        description="두 pseudo-mask 생성 방법을 GT와 비교 평가한다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--names",
        nargs=2,
        metavar=("A", "B"),
        required=True,
        help="비교할 두 방법 이름. 선택지: " + ", ".join(SUPPORTED_METHODS)
             + ". 예: --names medsam medsam-multi (delta = B - A)",
    )
    p.add_argument("--p", type=int, required=True, choices=(1, 5, 10, 25))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--box_expand_ratio",
        type=float,
        default=None,
        help="박스 확장 비율. medsam-multi를 쓸 때 필요하다.",
    )
    p.add_argument(
        "--min_component_ratio",
        type=float,
        default=None,
        help="최소 성분 비율. medsam-multi를 쓸 때 필요하다.",
    )
    p.add_argument(
        "--pseudo_root",
        default="/nfs/team/pseudo_masks",
        help="pseudo-mask 최상위 폴더 (이 아래 방법별 폴더는 자동으로 정해진다).",
    )
    p.add_argument("--gt_dir", default="/workspace/project/data/masks")
    p.add_argument(
        "--output_dir",
        default=None,
        help="결과 저장 폴더. 생략하면 이름과 인자에 따라 "
             "/nfs/team/eval/{A}_vs_{B}/p{p}_seed{seed}/{태그}/{split} 로 정해진다.",
    )
    p.add_argument("--gt_threshold", type=int, default=248)
    p.add_argument("--pseudo_threshold", type=int, default=0)
    p.add_argument("--split", default="V", choices=("U", "V"))
    p.add_argument(
        "--fill_missing",
        "--medsam",  # 이전 이름과의 호환용 별칭
        dest="fill_missing",
        action="store_true",
        help="없는 A/B 마스크를 512x512 전부 0인 마스크로 대체한다.",
    )
    a = p.parse_args()

    # ---- 이름과 필요한 인자 검사
    for name in a.names:
        if name not in SUPPORTED_METHODS:
            p.error(
                f"알 수 없는 방법 이름 {name!r}. "
                f"사용 가능: {', '.join(SUPPORTED_METHODS)}"
            )
    if a.names[0] == a.names[1]:
        p.error(f"--names에는 서로 다른 두 이름이 필요합니다: {a.names}")

    for name in a.names:
        for need in SUPPORTED_METHODS[name]:
            if getattr(a, need) is None:
                p.error(f"--names에 {name}이(가) 있으면 --{need}가 필요합니다.")
    for ratio_name in ("box_expand_ratio", "min_component_ratio"):
        v = getattr(a, ratio_name)
        if v is not None and v < 0:
            p.error(f"--{ratio_name}는 0 이상이어야 합니다.")

    # ---- 출력 폴더 기본값: 사용된 인자만 태그에 넣는다
    if a.output_dir is None:
        tags = []
        if "medsam-multi" in a.names:
            tags.append(f"r{a.min_component_ratio:g}")
            tags.append(f"m{a.box_expand_ratio:g}")
        tag = "_".join(tags) if tags else "default"
        a.output_dir = str(
            Path("/nfs/team/eval")
            / f"{a.names[0]}_vs_{a.names[1]}"
            / f"p{a.p:02d}_seed{a.seed}" / tag / a.split
        )
    return a


def resolve_manifest_path(name, a):
    """방법 이름과 인자로 manifest.csv 경로를 만든다 (각 생성 스크립트의 출력 규칙과 같다)."""
    root = Path(a.pseudo_root).expanduser()
    split = a.split.upper()
    pp = f"p{a.p:02d}"

    if name == "unet":
        path = root / "unet" / f"{pp}_seed{a.seed}" / split / "manifest.csv"
    elif name == "medsam":
        run_name = f"{pp}_seed{a.seed}"
        path = root / "medsam" / run_name / split / "manifest.csv"
    elif name == "medsam-multi":
        run_name = f"{pp}_seed{a.seed}"
        param_name = f"r{a.min_component_ratio:g}_m{a.box_expand_ratio:g}"
        path = root / "medsam_multi" / run_name / param_name / split / "manifest.csv"
    else:
        raise ValueError(f"Unknown method name: {name}")

    return path.resolve()


def resolve_mask_path(value, manifest_path):
    """manifest의 경로 값을, 실행 위치에 상관없이 찾을 수 있게 풀어서 돌려준다."""
    if pd.isna(value) or str(value).strip() == "":
        return None

    raw = Path(str(value).strip()).expanduser()
    if raw.is_absolute():
        return raw

    manifest_dir = Path(manifest_path).expanduser().resolve().parent
    candidates = [
        Path.cwd() / raw,
        manifest_dir / raw,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # 없는 파일이면, 에러 메시지에 쓸 manifest 기준 경로를 돌려준다
    return (manifest_dir / raw).resolve()


def load_mask(path, threshold, shape=None, inclusive=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"mask_not_found:{path}")

    with Image.open(path) as im:
        im = im.convert("L")
        if shape is not None and im.size != (shape[1], shape[0]):
            original_size = im.size
            im = im.resize(
                (shape[1], shape[0]),
                resample=Image.Resampling.NEAREST,
            )
            print(
                f"[MASK RESIZE] {path.name}: "
                f"{original_size} -> {(shape[1], shape[0])}"
            )
        arr = np.asarray(im)

    return arr >= threshold if inclusive else arr > threshold


def dice_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    denom = pred_sum + gt_sum

    if denom == 0:
        return 1.0, 1.0

    union = np.logical_or(pred, gt).sum()
    return float(2.0 * inter / denom), float(inter / union) if union else 1.0


def hd95(pred, gt):
    """대칭 HD95. 둘 다 비면 0, 한쪽만 비면 정의할 수 없으므로 NaN."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return np.nan

    structure = np.ones((3, 3), dtype=bool)
    pred_surface = pred ^ binary_erosion(
        pred, structure=structure, border_value=0
    )
    gt_surface = gt ^ binary_erosion(
        gt, structure=structure, border_value=0
    )

    d_gt = distance_transform_edt(~gt_surface)[pred_surface]
    d_pred = distance_transform_edt(~pred_surface)[gt_surface]
    return float(np.percentile(np.concatenate([d_gt, d_pred]), 95))


def read_manifest(manifest_path, name, split):
    """manifest를 읽어 split으로 거른 뒤 [image_id, mask_path] 두 열로 돌려준다."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{name} manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)

    if "image_id" not in df.columns:
        raise ValueError(f"{name} manifest missing column: 'image_id'")

    if PATH_COLUMN not in df.columns:
        raise ValueError(
            f"{name} manifest needs column {PATH_COLUMN!r}; "
            f"found columns: {list(df.columns)}"
        )

    df["image_id"] = df["image_id"].astype(str)
    if "split" in df.columns:
        df = df[df["split"].astype(str).str.upper() == split.upper()].copy()

    if df["image_id"].duplicated().any():
        raise ValueError(f"{name} manifest has duplicate image_id")

    return df[["image_id", PATH_COLUMN]]


def load_prediction(value, manifest_path, method, image_id, threshold, fill_missing):
    path = resolve_mask_path(value, manifest_path)

    if path is None or not path.is_file():
        if not fill_missing:
            raise FileNotFoundError(
                f"{method} pseudo-mask missing for image_id={image_id}; "
                f"manifest_value={value!r}; resolved_path={path}"
            )

        print(
            f"[ZERO MASK] {method} | {image_id} | "
            f"missing path={value!r} | shape={ZERO_MASK_SHAPE}"
        )
        return np.zeros(ZERO_MASK_SHAPE, dtype=bool), None, True

    mask = load_mask(
        path,
        threshold=threshold,
        inclusive=False,
    )
    return mask, path, False


def main():
    a = parse_args()
    name_a, name_b = a.names

    manifest_a = resolve_manifest_path(name_a, a)
    manifest_b = resolve_manifest_path(name_b, a)

    ma = read_manifest(manifest_a, name_a, a.split)
    mb = read_manifest(manifest_b, name_b, a.split)

    pair = ma.rename(columns={"mask_path": "path_a"}).merge(
        mb.rename(columns={"mask_path": "path_b"}),
        on="image_id",
        how="inner",
        validate="one_to_one",
    )

    print(
        f"{name_a} {a.split}={len(ma)}, {name_b} {a.split}={len(mb)}, "
        f"matched={len(pair)}"
    )
    print(f"[PATH] {name_a} manifest: {manifest_a}")
    print(f"[PATH] {name_b} manifest: {manifest_b}")
    print(f"[PATH] Output dir: {a.output_dir}")
    print(f"[PATH] Current working directory: {Path.cwd()}")

    if pair.empty:
        raise RuntimeError("No matching image_id values.")

    gt_dir = Path(a.gt_dir).expanduser()
    out, errors = [], []
    missing_count = {name_a: 0, name_b: 0}
    empty_count = {name_a: 0, name_b: 0}

    for n, r in enumerate(pair.itertuples(index=False), 1):
        try:
            gt_path = gt_dir / f"{r.image_id}.png"
            if not gt_path.is_file():
                raise FileNotFoundError(f"GT mask not found: {gt_path}")

            # A 예측 로드 (--fill_missing이면 없는 파일을 빈 마스크로 대체)
            pa, path_a, a_missing = load_prediction(
                r.path_a, manifest_a, name_a, r.image_id,
                a.pseudo_threshold, a.fill_missing,
            )

            # GT는 A 예측의 해상도에 맞춘다
            gt = load_mask(
                gt_path,
                a.gt_threshold,
                shape=pa.shape,
                inclusive=True,
            )

            # B 예측 로드
            pb, path_b, b_missing = load_prediction(
                r.path_b, manifest_b, name_b, r.image_id,
                a.pseudo_threshold, a.fill_missing,
            )

            # 대체 마스크는 512x512이다. 지표 계산 전에 크기가 모두 같아야 한다.
            if pa.shape != gt.shape or pb.shape != gt.shape:
                raise ValueError(
                    f"Shape mismatch for {r.image_id}: "
                    f"GT={gt.shape}, {name_a}={pa.shape}, {name_b}={pb.shape}. "
                    f"Fallback mask shape is {ZERO_MASK_SHAPE}."
                )

            da, ia = dice_iou(pa, gt)
            db, ib = dice_iou(pb, gt)
            ha, hb = hd95(pa, gt), hd95(pb, gt)

            gt_area_ratio = float(gt.sum() / gt.size)
            area_bin = int(
                np.digitize(gt_area_ratio, [0.00966009, 0.0180486])
            ) + 1

            missing_count[name_a] += int(a_missing)
            missing_count[name_b] += int(b_missing)
            empty_count[name_a] += int(not pa.any())
            empty_count[name_b] += int(not pb.any())

            out.append({
                "image_id": r.image_id,
                "gt_path": str(gt_path),
                f"{name_a}_mask_path": str(path_a) if path_a else "",
                f"{name_b}_mask_path": str(path_b) if path_b else "",
                f"{name_a}_mask_missing_replaced": a_missing,
                f"{name_b}_mask_missing_replaced": b_missing,
                "gt_pixel_count": int(gt.sum()),
                f"{name_a}_pixel_count": int(pa.sum()),
                f"{name_b}_pixel_count": int(pb.sum()),
                f"{name_a}_dice": da,
                f"{name_b}_dice": db,
                "delta_dice": db - da,
                f"{name_a}_iou": ia,
                f"{name_b}_iou": ib,
                "delta_iou": ib - ia,
                f"{name_a}_hd95": ha,
                f"{name_b}_hd95": hb,
                "delta_hd95": (
                    hb - ha
                    if np.isfinite(ha) and np.isfinite(hb)
                    else np.nan
                ),
                "area_bin": area_bin,
            })

        except Exception as e:
            errors.append({
                "image_id": r.image_id,
                "error": str(e),
            })

        if n % 25 == 0 or n == len(pair):
            print(f"Processed {n}/{len(pair)}")

    if not out:
        raise RuntimeError(
            "No successful evaluations. Check evaluation_errors.csv/logs."
        )

    df = pd.DataFrame(out)
    summary_rows = []
    delta_label = f"{name_b}_minus_{name_a}"

    for metric in ("dice", "iou", "hd95"):
        for method in (name_a, name_b):
            values = pd.to_numeric(
                df[f"{method}_{metric}"], errors="coerce"
            ).dropna()
            summary_rows.append({
                "metric": metric,
                "method": method,
                "n": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
            })

        delta = pd.to_numeric(
            df[f"delta_{metric}"], errors="coerce"
        ).dropna()
        summary_rows.append({
            "metric": metric,
            "method": delta_label,
            "n": len(delta),
            "mean": delta.mean(),
            "median": delta.median(),
            "std": delta.std(),
        })

    summary = pd.DataFrame(summary_rows)
    output_dir = Path(a.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{name_a}_vs_{name_b}"
    per_image_path = output_dir / f"{tag}_per_image.csv"
    summary_path = output_dir / f"{tag}_summary.csv"
    error_path = output_dir / f"{tag}_evaluation_errors.csv"

    df.to_csv(per_image_path, index=False)
    summary.to_csv(summary_path, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(error_path, index=False)
    elif error_path.exists():
        error_path.unlink()

    print("\n========== MASK DIAGNOSTICS ==========")
    print(f"Successful evaluations: {len(df)}/{len(pair)}")
    print(f"Errors: {len(errors)}")
    for name in (name_a, name_b):
        print(f"{name} missing -> zero mask: {missing_count[name]}")
    for name in (name_a, name_b):
        print(f"{name} empty masks (including genuine empty masks): {empty_count[name]}")
    print("Note: HD95 is NaN when exactly one of prediction/GT is empty.")
    print(f"Note: delta_* = {name_b} - {name_a}")
    print("======================================\n")

    print(f"Per-image: {per_image_path}")
    print(f"Summary:   {summary_path}")
    if errors:
        print(f"Errors:    {error_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
