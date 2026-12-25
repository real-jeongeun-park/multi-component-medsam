#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
하나의 pseudo-mask 생성 방법을 V(또는 U) 데이터의 GT 마스크와 비교 평가한다.

- 이미지마다 pseudo-mask를 GT와 비교해 Dice, IoU, HD95를 계산한다.
- 결과는 이미지별 CSV와 요약(summary) CSV로 저장한다.

평가할 수 있는 방법 이름(--name)과 manifest 위치:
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
  # MedSAM-multi, V 데이터, p=10, seed=1
  python teacher/evaluate_pseudo_mask.py \\
      --name medsam-multi \\
      --p 10 --seed 1 \\
      --min_component_ratio 0.05 --box_expand_ratio 0.3 \\
      --fill_missing

"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

from student.training.evaluate import (
    DEFAULT_CONFIG, EvalRules, binary_metrics, load_yaml_strict,
)

ZERO_MASK_SHAPE = (512, 512)
PATH_COLUMN = "mask_path"

SUPPORTED_METHODS = {
    "unet": (),
    "medsam": (),
    "medsam-multi": ("box_expand_ratio", "min_component_ratio"),
}

def parse_args():
    p = argparse.ArgumentParser(
        description="pseudo-mask 생성 방법 하나를 GT와 비교 평가한다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--name",
        required=True,
        choices=tuple(SUPPORTED_METHODS),
        help="평가할 방법 이름.",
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
    )
    p.add_argument("--gt_threshold", type=int, default=248)
    p.add_argument("--pseudo_threshold", type=int, default=0)
    p.add_argument("--split", default="V", choices=("U", "V"))
    p.add_argument(
        "--fill_missing",
        "--medsam",  # 이전 이름과의 호환용 별칭
        dest="fill_missing",
        action="store_true",
        help="없는 예측 마스크를 512x512 전부 0인 마스크로 대체한다.",
    )
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = p.parse_args()

    # ---- 필요한 인자 검사
    for need in SUPPORTED_METHODS[a.name]:
        if getattr(a, need) is None:
            p.error(f"--name {a.name}에는 --{need}가 필요합니다.")
    for ratio_name in ("box_expand_ratio", "min_component_ratio"):
        v = getattr(a, ratio_name)
        if v is not None and v < 0:
            p.error(f"--{ratio_name}는 0 이상이어야 합니다.")

    # ---- 출력 폴더 기본값: 사용된 인자만 태그에 넣는다
    if a.output_dir is None:
        if a.name == "medsam-multi":
            tag = f"{a.name}_r{a.min_component_ratio:g}_m{a.box_expand_ratio:g}_p{a.p:02d}_seed{a.seed}"
        else:
            tag = f"{a.name}_p{a.p:02d}_seed{a.seed}"

        a.output_dir = str(
            Path("/nfs/team/eval")
            / a.split / "pseudo-masks"
            / tag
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
    name = a.name

    manifest = resolve_manifest_path(name, a)
    df_manifest = read_manifest(manifest, name, a.split)

    print(f"{name} {a.split}={len(df_manifest)}")
    print(f"[PATH] {name} manifest: {manifest}")
    print(f"[PATH] Output dir: {a.output_dir}")
    print(f"[PATH] Current working directory: {Path.cwd()}")

    if df_manifest.empty:
        raise RuntimeError(f"No rows for split={a.split} in manifest.")
  
    rules = EvalRules.from_cfg(load_yaml_strict(a.config))
    print(f"[RULE] empty HD95: {rules.hd95_empty}")

    gt_dir = Path(a.gt_dir).expanduser()
    out, errors = [], []
    missing_count = 0
    empty_count = 0
    total = len(df_manifest)

    for n, r in enumerate(df_manifest.itertuples(index=False), 1):
        try:
            gt_path = gt_dir / f"{r.image_id}.png"
            if not gt_path.is_file():
                raise FileNotFoundError(f"GT mask not found: {gt_path}")

            # 예측 로드 (--fill_missing이면 없는 파일을 빈 마스크로 대체)
            pred, pred_path, is_missing = load_prediction(
                r.mask_path, manifest, name, r.image_id,
                a.pseudo_threshold, a.fill_missing,
            )

            # GT는 예측의 해상도에 맞춘다
            gt = load_mask(
                gt_path,
                a.gt_threshold,
                shape=pred.shape,
                inclusive=True,
            )

            m = binary_metrics(pred, gt, rules)

            gt_area_ratio = float(gt.sum() / gt.size)
            area_bin = int(
                np.digitize(gt_area_ratio, [0.00966009, 0.0180486])
            ) + 1

            missing_count += int(is_missing)
            empty_count += int(not pred.any())

            out.append({
                "image_id": r.image_id,
                "gt_path": str(gt_path),
                "mask_path": str(pred_path) if pred_path else "",
                "mask_missing_replaced": is_missing,
                "gt_pixel_count": int(gt.sum()),
                "pred_pixel_count": int(pred.sum()),
                "dice": m["dice"],
                "iou": m["iou"],
                "hd95": m["hd95"],
                "area_bin": area_bin,
            })

        except Exception as e:
            errors.append({
                "image_id": r.image_id,
                "error": str(e),
            })

        if n % 25 == 0 or n == total:
            print(f"Processed {n}/{total}")

    output_dir = Path(a.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / f"{name}_per_image.csv"
    summary_path = output_dir / f"{name}_summary.csv"
    error_path = output_dir / f"{name}_evaluation_errors.csv"

    if errors:
        pd.DataFrame(errors).to_csv(error_path, index=False)
    elif error_path.exists():
        error_path.unlink()

    if not out:
        raise RuntimeError(
            f"No successful evaluations. First error: {errors[0]['error']}"
        )

    df = pd.DataFrame(out)
    summary_rows = []
    for metric in ("dice", "iou", "hd95"):
        values = pd.to_numeric(df[metric], errors="coerce").dropna()
        summary_rows.append({
            "metric": metric,
            "method": name,
            "n": len(values),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
        })
    summary = pd.DataFrame(summary_rows)

    df.to_csv(per_image_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n========== MASK DIAGNOSTICS ==========")
    print(f"Successful evaluations: {len(df)}/{total}")
    print(f"Errors: {len(errors)}")
    print(f"{name} missing -> zero mask: {missing_count}")
    print(f"{name} empty masks (including genuine empty masks): {empty_count}")
    print("======================================\n")

    print(f"Per-image: {per_image_path}")
    print(f"Summary:   {summary_path}")
    if errors:
        print(f"Errors:    {error_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
