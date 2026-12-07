#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
U-Net pseudo-mask의 연결 성분(connected component)을 각각 독립된 박스 프롬프트로 사용해
MedSAM pseudo-mask를 생성한다.

처리 순서:
  1. 이미지마다 U-Net pseudo-mask를 불러온다.
  2. 8-연결 기준으로 전경(foreground) 연결 성분을 추출한다.
  3. (성분 넓이 / 가장 큰 성분 넓이) > min_component_ratio 인 성분만 남긴다.
  4. 넓이 내림차순으로 정렬하고, 최대 max_components개까지만 사용한다.
  5. 선택된 성분마다 bounding box를 하나씩 만든다.
  6. 이미지는 한 번만 인코딩하고, 박스마다 MedSAM을 따로 실행한다.
  7. 성공한 MedSAM 예측을 모두 합집합(union)으로 합쳐 최종 pseudo-mask 하나로 저장한다.
  8. 성분별 예측과 manifest(csv)를 함께 저장한다.

이 스크립트는 GT 마스크를 읽지 않는다.

예시
  python teacher/generate/multi_component_prompting_pseudo_masks.py --p 10 --seed 0 --split U \
  --max_components 3 --min_component_ratio 0.05 --box_expand_ratio 0.3

"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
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
    load_medsam,
    encode_image,
    predict_mask,
)


# manifest.csv에 저장할 열 목록 (이 순서대로 저장된다)
MANIFEST_COLUMNS = [
    "image_id",
    "image_path",
    "unet_pseudo_mask_path",
    "mask_path",
    "image_width",
    "image_height",
    "p",
    "seed",
    "split",
    "max_components",
    "min_component_ratio",
    "box_expand_ratio",
    "num_components_total",
    "num_components_selected",
    "selected_component_areas",
    "selected_component_area_ratios",
    "selected_component_boxes",
    "pseudo_mask_status",
    "failure_reason",
]


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "U-Net pseudo-mask의 여러 연결 성분으로 "
            "MedSAM pseudo-mask를 생성한다."
        )
    )

    ap.add_argument("--p", type=int, choices=[1, 5, 10, 25], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=["U", "V"], required=True)

    # 입력으로 쓸 U-Net pseudo-mask 폴더. 생략하면 프로젝트 규칙 경로를 사용한다:
    # /nfs/team/pseudo_masks/unet/p{p}/seed{seed}/{split}/masks
    ap.add_argument("--unet_mask_dir", default=None)
    ap.add_argument("--image_dir", default=str(PROJECT_ROOT / "data" / "images"))
    ap.add_argument("--image_ext", default=".jpg")

    ap.add_argument("--max_components", type=int, default=3)
    ap.add_argument(
        "--min_component_ratio",
        type=float,
        default=0.10,
        help=(
            "(성분 넓이 / 가장 큰 성분 넓이)가 이 값보다 클 때만 그 성분을 사용한다 "
            "(초과 조건, 같으면 제외). 기본값 0.10."
        ),
    )
    ap.add_argument(
        "--component_threshold",
        type=float,
        default=0.0,
        help=(
            "U-Net pseudo-mask 픽셀 값이 이 값보다 크면 전경으로 본다 (초과 조건). "
            "0/255 이진 마스크라면 기본값 0이 적절하다."
        ),
    )

    ap.add_argument("--checkpoint", default=WEIGHTS_PATH)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--box_expand_ratio",
        type=float,
        default=0.0,
        help=(
            "각 성분 박스의 가로·세로를 중심 기준으로 이 비율만큼 키운다. "
            "예: 0.2는 +20%%."
        ),
    )

    ap.add_argument(
        "--output_root",
        default=str(NFS_PATH / "pseudo_masks" / "medsam_multi"),
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--image_size", type=int, default=512)

    return ap.parse_args()


def resolve_image_path(image_id, image_dir, image_ext):
    """원본 이미지 경로를 만든다. 파일이 없으면 에러."""
    path = Path(image_dir) / f"{image_id}{image_ext}"
    if not path.is_file():
        raise FileNotFoundError(f"Original image not found: {path}")
    return path


def resolve_unet_mask_dir(args):
    """U-Net pseudo-mask 폴더 경로를 정한다 (--unet_mask_dir 우선, 없으면 프로젝트 규칙 경로)."""
    if args.unet_mask_dir:
        return Path(args.unet_mask_dir).expanduser().resolve()

    return (
        NFS_PATH
        / "pseudo_masks"
        / "unet"
        / f"p{args.p:02d}"
        / f"seed{args.seed}"
        / args.split
        / "masks"
    ).resolve()


def get_image_ids(split, p, seed, image_size):
    """프로젝트의 데이터셋 split을 기준으로 이미지 ID 목록을 만든다 (이 목록이 정답 목록)."""
    if split == "U":
        ds = SegDataset(
            "P",
            seed=seed,
            p=p,
            role="U",
            mode="image_only",
            image_size=image_size,
        )
    else:
        ds = SegDataset("V", mode="image_only", image_size=image_size)

    return [str(x) for x in ds.ids]


def load_grayscale_image(image_path, image_size):
    """원본 이미지를 흑백으로 읽어 image_size x image_size로 리사이즈한다 (bilinear)."""
    with Image.open(image_path) as im:
        image = np.asarray(
            im.convert("L").resize(
                (image_size, image_size),
                resample=Image.Resampling.BILINEAR,
            )
        )
    return image


def load_binary_unet_mask(mask_path, image_size, threshold):
    """U-Net pseudo-mask를 읽어 threshold 초과 픽셀을 1로 하는 0/1 마스크로 바꾼다."""
    with Image.open(mask_path) as im:
        mask = np.asarray(im.convert("L"))

    # 크기가 다르면 nearest로 맞춘다 (마스크 값이 섞이지 않게)
    if mask.shape != (image_size, image_size):
        mask = np.asarray(
            Image.fromarray(mask).resize(
                (image_size, image_size),
                resample=Image.Resampling.NEAREST,
            )
        )

    return (mask > threshold).astype(np.uint8)


def extract_selected_components(binary_mask, max_components, min_component_ratio):
    """
    8-연결 기준 연결 성분을 추출해, 넓이 내림차순으로 선택된 성분을 반환한다.

    반환: (선택된 성분 리스트, 전체 성분 수)
    각 성분 dict의 키: area, area_ratio, bbox=[x1,y1,x2,y2], rank
    bbox는 0부터 시작하는 XYXY 좌표를 쓴다.
    """
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8),
        connectivity=8,
    )

    # label 0은 배경이므로 1부터 순회
    components = []
    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])

        components.append(
            {
                "area": area,
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
            }
        )

    # 전경이 아예 없으면 선택할 성분도 없다
    if not components:
        return [], 0

    components.sort(key=lambda item: item["area"], reverse=True)
    largest_area = components[0]["area"]

    selected = []
    for component in components:
        ratio = component["area"] / float(largest_area)

        # 가장 큰 성분 대비 넓이 비율이 설정값 "초과"일 때만 선택한다 (같으면 제외)
        if ratio > min_component_ratio:
            component["area_ratio"] = float(ratio)
            selected.append(component)

        # 넓이가 큰 순서로 돌고 있으므로, 개수가 차면 나머지는 볼 필요 없다
        if len(selected) >= max_components:
            break

    # 선택된 성분에 1부터 순위를 매긴다 (1 = 가장 큰 성분)
    for rank, component in enumerate(selected, start=1):
        component["rank"] = rank

    return selected, len(components)


def expand_box(box, ratio, width, height):
    """XYXY 박스를 중심 기준으로 ratio만큼 키우고, 이미지 경계를 넘지 않게 자른다."""
    x1, y1, x2, y2 = map(float, box)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    new_w = (x2 - x1) * (1.0 + ratio)
    new_h = (y2 - y1) * (1.0 + ratio)

    expanded = [
        float(np.clip(cx - new_w / 2.0, 0, width)),
        float(np.clip(cy - new_h / 2.0, 0, height)),
        float(np.clip(cx + new_w / 2.0, 0, width)),
        float(np.clip(cy + new_h / 2.0, 0, height)),
    ]

    if not (expanded[2] > expanded[0] and expanded[3] > expanded[1]):
        raise ValueError(f"Invalid expanded bounding box: {expanded}")

    return expanded


def validate_prediction(pred, expected_shape):
    """MedSAM 예측의 크기를 확인하고 0/1 마스크로 통일한다."""
    pred = np.asarray(pred)

    if pred.shape != expected_shape:
        raise ValueError(
            f"Unexpected MedSAM mask shape {pred.shape}; expected {expected_shape}"
        )

    # predictor.predict_mask는 threshold를 적용한 이진 마스크를 돌려준다고 가정한다.
    # 0이 아닌 값은 모두 전경(1)으로 바꿔 0/1 마스크로 통일한다.
    return (pred > 0).astype(np.uint8)


def save_binary_mask(mask, path):
    """0/1 마스크를 0/255 PNG로 저장한다. 임시 파일에 먼저 쓴 뒤 교체해서, 도중에 끊겨도 깨진 파일이 남지 않는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp" + path.suffix)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(
        tmp_path,
        format="PNG",
    )
    os.replace(tmp_path, path)


def main():
    args = parse_args()

    # ---- 인자 검사
    if args.max_components < 1:
        raise ValueError("--max_components must be >= 1.")
    if not (0.0 <= args.min_component_ratio < 1.0):
        raise ValueError("--min_component_ratio must be in [0, 1).")
    if args.box_expand_ratio < 0:
        raise ValueError("--box_expand_ratio must be >= 0.")
    if not (0.0 < args.threshold < 1.0):
        raise ValueError("--threshold must be between 0 and 1.")
    if args.image_size <= 0:
        raise ValueError("--image_size must be positive.")

    # ---- 처리할 이미지 목록 (--max_images가 있으면 앞에서부터 그 개수만, 테스트용)
    image_size = args.image_size
    image_ids = get_image_ids(args.split, args.p, args.seed, image_size)

    if args.max_images is not None:
        if args.max_images < 1:
            raise ValueError("--max_images must be >= 1 when specified.")
        image_ids = image_ids[:args.max_images]

    # ---- U-Net pseudo-mask 폴더와 MedSAM 모델 준비
    unet_mask_dir = resolve_unet_mask_dir(args)
    if not unet_mask_dir.is_dir():
        raise NotADirectoryError(
            f"U-Net pseudo-mask directory not found: {unet_mask_dir}"
        )

    device = torch.device(args.device)
    model = load_medsam(checkpoint=args.checkpoint, device=str(device))
    model.eval()

    # ---- 출력 폴더. 예: .../p10_seed0/r0.05_m0.2/U/
    #      masks/ = 최종 pseudo-mask, component_masks/ = 성분별 예측, manifest.csv = 결과 목록
    run_name = f"p{args.p:02d}_seed{args.seed}"
    param_name = f"r{args.min_component_ratio:g}_m{args.box_expand_ratio:g}"

    out_dir = Path(args.output_root) / run_name / param_name / args.split
    mask_dir = out_dir / "masks"
    component_mask_dir = out_dir / "component_masks"
    manifest_path = out_dir / "manifest.csv"

    mask_dir.mkdir(parents=True, exist_ok=True)
    component_mask_dir.mkdir(parents=True, exist_ok=True)

    # 이미 만든 결과를 실수로 덮어쓰지 않도록 막는다
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}. Use --overwrite to replace."
        )

    # ---- 이미지별 처리. 결과는 rows에 쌓았다가 마지막에 manifest로 저장한다
    rows = []
    n_success = 0
    n_no_source_mask = 0
    n_no_component = 0
    n_no_prediction = 0
    n_prompt_success_total = 0

    for i, image_id in enumerate(image_ids, start=1):
        image_path = resolve_image_path(image_id, args.image_dir, args.image_ext)
        source_mask_path = unet_mask_dir / f"{image_id}.png"
        final_mask_path = mask_dir / f"{image_id}.png"

        image_width = image_size
        image_height = image_size
        # status 값의 의미
        #   success        : 최종 pseudo-mask 저장됨
        #   no_mask        : 박스는 있었지만 MedSAM 예측이 전부 비었거나 실패함
        #   no_component   : 필터링 후 남은 연결 성분이 없음
        #   no_source_mask : U-Net pseudo-mask 파일이 없음
        #   error          : 그 외 예외
        status = "no_mask"
        failure_reason = ""
        num_components_total = 0
        selected = []
        prompt_success_count = 0

        try:
            if not source_mask_path.is_file():
                raise FileNotFoundError(
                    f"U-Net pseudo-mask not found: {source_mask_path}"
                )

            image = load_grayscale_image(image_path, image_size)
            image_height, image_width = image.shape[:2]

            source_mask = load_binary_unet_mask(
                source_mask_path,
                image_size=image_size,
                threshold=args.component_threshold,
            )

            selected, num_components_total = extract_selected_components(
                source_mask,
                max_components=args.max_components,
                min_component_ratio=args.min_component_ratio,
            )

            # 남은 성분이 없으면 MedSAM을 돌리지 않고 넘어간다
            if not selected:
                status = "no_component"
                failure_reason = "no_foreground_component_after_filtering"
                n_no_component += 1
            else:
                # 이미지 인코더는 이미지당 한 번만 실행하고, 박스 프롬프트만 바꿔가며 사용한다
                with torch.no_grad():
                    embedding, image_hw = encode_image(model, image)

                    final_mask = np.zeros(
                        (image_height, image_width),
                        dtype=np.uint8,
                    )

                    # 선택된 성분(박스)마다 MedSAM을 따로 실행한다
                    for component in selected:
                        rank = component["rank"]
                        prompt_box = expand_box(
                            component["bbox"],
                            ratio=args.box_expand_ratio,
                            width=image_width,
                            height=image_height,
                        )

                        try:
                            pred = predict_mask(
                                model,
                                embedding,
                                prompt_box,
                                image_hw,
                                threshold=float(args.threshold),
                            )
                            pred = validate_prediction(
                                pred,
                                expected_shape=(image_height, image_width),
                            )

                            # 예측이 비어 있으면 저장·합치기 없이 넘어간다
                            if int(pred.sum()) > 0:
                                # 성분별 예측 저장
                                save_binary_mask(
                                    pred,
                                    component_mask_dir / f"{image_id}_c{rank:02d}.png",
                                )

                                # 성공한 예측은 최종 마스크에 합집합으로 합친다
                                final_mask |= pred
                                prompt_success_count += 1

                        # 성분 하나가 실패해도 나머지 성분은 계속 처리한다
                        except Exception as exc:
                            print(
                                f"[WARN] {image_id} component {rank}: "
                                f"{type(exc).__name__}: {exc}"
                            )

                # 합친 결과에 전경이 하나라도 있어야 성공으로 본다
                if int(final_mask.sum()) > 0:
                    save_binary_mask(final_mask, final_mask_path)
                    status = "success"
                    failure_reason = ""
                    n_success += 1
                    n_prompt_success_total += prompt_success_count
                else:
                    status = "no_mask"
                    failure_reason = "all_component_predictions_empty_or_failed"
                    n_no_prediction += 1

        # U-Net pseudo-mask 파일이 없는 경우
        except FileNotFoundError as exc:
            status = "no_source_mask"
            failure_reason = str(exc)
            n_no_source_mask += 1
            print(f"[WARN] {image_id}: {failure_reason}")

        # 그 외 예상 못 한 에러는 기록만 하고 다음 이미지로 넘어간다
        except Exception as exc:
            status = "error"
            failure_reason = f"{type(exc).__name__}: {exc}"
            n_no_prediction += 1
            print(f"[WARN] {image_id}: {failure_reason}")

        # ---- manifest 한 줄 기록
        selected_areas = [int(c["area"]) for c in selected]
        selected_ratios = [float(c["area_ratio"]) for c in selected]
        selected_boxes = [c["bbox"] for c in selected]

        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "unet_pseudo_mask_path": (
                    str(source_mask_path) if source_mask_path.is_file() else ""
                ),
                "mask_path": (
                    str(final_mask_path) if status == "success" else ""
                ),
                "image_width": int(image_width),
                "image_height": int(image_height),
                "p": args.p,
                "seed": args.seed,
                "split": args.split,
                "max_components": args.max_components,
                "min_component_ratio": args.min_component_ratio,
                "box_expand_ratio": args.box_expand_ratio,
                "num_components_total": int(num_components_total),
                "num_components_selected": int(len(selected)),
                "selected_component_areas": json.dumps(selected_areas),
                "selected_component_area_ratios": json.dumps(selected_ratios),
                "selected_component_boxes": json.dumps(selected_boxes),
                "pseudo_mask_status": status,
                "failure_reason": failure_reason,
            }
        )

        # 50장마다, 그리고 마지막에 진행 상황 출력
        if i % 50 == 0 or i == len(image_ids):
            print(
                f"[{i}/{len(image_ids)}] "
                f"success={n_success}, "
                f"no_source_mask={n_no_source_mask}, "
                f"no_component={n_no_component}, "
                f"no_prediction={n_no_prediction}, "
                f"successful_prompts={n_prompt_success_total}"
            )

    # ---- manifest 저장 (임시 파일에 먼저 쓴 뒤 교체)
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    tmp_manifest = manifest_path.with_name(manifest_path.stem + ".tmp.csv")
    manifest.to_csv(tmp_manifest, index=False)
    os.replace(tmp_manifest, manifest_path)

    # ---- 최종 요약 출력
    print("\nDone.")
    print(f"Images: {len(manifest)}")
    print(f"Successful final masks: {n_success}")
    print(f"Missing source masks: {n_no_source_mask}")
    print(f"No selected components: {n_no_component}")
    print(f"No final MedSAM prediction: {n_no_prediction}")
    print(f"Successful component prompts: {n_prompt_success_total}")
    print(f"U-Net mask directory: {unet_mask_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Final masks: {mask_dir}")
    print(f"Individual component predictions: {component_mask_dir}")


if __name__ == "__main__":
    main()
