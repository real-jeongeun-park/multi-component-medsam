"""
student/training/evaluate.py

공통 평가 코드: Dice, IoU, HD95 (이미지별 계산 -> 평균). 모든 방법이 이 파일 하나로 평가한다.

────────────────────────────────────────────────────────────────────────
평가 규칙은 configs/experiment_config.yaml 의 eval 항목 하나에서만 읽는다 (체크포인트에 저장된 cfg가 아니라 "현재" yaml).
  eval.threshold        : 0.5  (models/unet.py의 PRED_THRESHOLD와 다르면 에러)
  eval.empty_prediction : GT가 있는데 예측이 비었을 때의 점수
        dice: 0, iou: 0
        hd95: max_penalty  -> 이미지 대각선 길이(픽셀). 512x512면 약 724.1. ("nan"이면 평균에서 제외, 숫자면 그 값)
  eval.reach_rate / eval.recovery_ratio : 문자열은 문서용. 계산은 reach_rate(), recovery_ratio() 함수가 한다

기타 약속
- 예측 이진화는 models/unet.py의 predict_mask / PRED_THRESHOLD와 동일 (eval.threshold와 불일치 시 에러).
- HD95는 "픽셀" 단위, 평가 해상도(data.image_size)에서 계산한다. 256과 512 결과는 직접 비교하지 말 것.
  HD95 정의: MedPy와 동일. max(95퍼센타일(pred->GT 표면거리), 95퍼센타일(GT->pred 표면거리))
- GT가 비어 있는 이미지(종양 없음)는 예측도 비면 Dice=IoU=1, HD95=0 으로 처리하고, 개수를 따로 보고한다.
- T는 --split T --allow_test 를 명시해야만 읽는다. 과적합 확인용 체크포인트로는 T 평가 불가.
- U의 GT는 여기서 읽지 않는다. pseudo-mask 품질(V에서의 Dice 등)은 binary_metrics()를 가져다 쓰면 된다.

사용 예
  python student/training/evaluate.py --tag unet --p 5 --seed 0                              # V에서 평가
  python student/training/evaluate.py --tag proposed --p 5 --seed 0 --split T --allow_test   # T에서 평가
  python student/training/evaluate.py --tag proposed --ckpt some/path.pt --p 5 --seed 0      # 체크포인트 직접 지정
  python student/training/evaluate.py --selftest                                             # 동작 확인

"""
import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt

from models.unet import PRED_THRESHOLD, build_model, predict_mask

DEFAULT_CONFIG = PROJ / "configs" / "experiment_config.yaml"
NFS_PATH = Path("/nfs/team")
PSEUDO_ROOT = Path("/nfs/team/pseudo_masks")      # pseudo-mask manifest 루트 (고정)
METRICS = ("dice", "iou", "hd95")


# ---------------------------------------------------------------- pseudo-mask manifest 경로
_PSEUDO_DIRS = {"unet": "unet", "medsam": "medsam", "medsam-multi": "medsam_multi"}


def pseudo_manifest_path(method, p, seed, split, min_component_ratio=None, box_expand_ratio=None, root=PSEUDO_ROOT):
    """
    pseudo-mask manifest.csv 경로.
      unet         : {root}/unet/p{p:02d}_seed{seed}/{split}/manifest.csv
      medsam       : {root}/medsam/p{p:02d}_seed{seed}/{split}/manifest.csv
      medsam-multi : {root}/medsam_multi/p{p:02d}_seed{seed}/r{min_component_ratio:g}_m{box_expand_ratio:g}/{split}/manifest.csv
    medsam-multi만 min_component_ratio, box_expand_ratio가 필요하고, 다른 방법에 주면 에러 (조용히 무시하지 않음).
    """
    if method not in _PSEUDO_DIRS:
        raise ValueError(f"알 수 없는 method '{method}' (가능: {sorted(_PSEUDO_DIRS)})")
    base = Path(root) / _PSEUDO_DIRS[method] / f"p{p:02d}_seed{seed}"
    if method == "medsam-multi":
        if min_component_ratio is None or box_expand_ratio is None:
            raise ValueError("medsam-multi는 min_component_ratio와 box_expand_ratio가 필요합니다.")
        base = base / f"r{min_component_ratio:g}_m{box_expand_ratio:g}"
    elif min_component_ratio is not None or box_expand_ratio is not None:
        raise ValueError(f"{method}에는 min_component_ratio / box_expand_ratio를 줄 수 없습니다.")
    return base / split / "manifest.csv"


# ---------------------------------------------------------------- 규칙
def load_yaml_strict(path):
    """yaml을 읽되, 같은 매핑 안에서 키가 중복되면 에러 (뒤의 값이 앞의 값을 조용히 덮어쓰는 사고 방지)."""
    class _Loader(yaml.SafeLoader):
        pass

    def _construct(loader, node, deep=False):
        seen = set()
        for k_node, _ in node.value:
            k = loader.construct_object(k_node, deep=deep)
            if k in seen:
                raise SystemExit(f"{path}: 키 '{k}'가 중복되어 있습니다 (줄 {k_node.start_mark.line + 1}). "
                                 "하나로 합치세요. 중복되면 yaml은 마지막 것만 남기고 나머지를 버립니다.")
            seen.add(k)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)

    _Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct)
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader)


@dataclass
class EvalRules:
    threshold: float = PRED_THRESHOLD
    empty_dice: float = 0.0                         # GT 있음 + 예측 비었음 (또는 반대)일 때의 Dice
    empty_iou: float = 0.0
    hd95_empty: object = "max_penalty"              # "max_penalty"(=이미지 대각선) | "nan" | 숫자

    @staticmethod
    def from_cfg(cfg):
        """experiment_config 전체 dict 또는 eval 항목 dict."""
        e = dict((cfg or {}).get("eval", cfg) or {})
        thr = float(e.get("threshold") if e.get("threshold") is not None else PRED_THRESHOLD)
        if abs(thr - PRED_THRESHOLD) > 1e-9:
            raise ValueError(f"eval.threshold({thr})가 unet.py의 PRED_THRESHOLD({PRED_THRESHOLD})와 다릅니다.")

        ep = dict(e.get("empty_prediction") or {})
        unknown = set(ep) - {"dice", "iou", "hd95"}
        if unknown:
            raise ValueError(f"eval.empty_prediction에 알 수 없는 키: {sorted(unknown)}")
        h = ep.get("hd95", "max_penalty")
        if isinstance(h, str) and h not in ("max_penalty", "nan"):
            h = float(h)

        return EvalRules(threshold=thr, empty_dice=float(ep.get("dice", 0)), empty_iou=float(ep.get("iou", 0)),
                         hd95_empty=h)


# ---------------------------------------------------------------- 지표
def _surface(mask):
    """경계 픽셀 (이미지 가장자리의 마스크도 경계로 취급)."""
    return mask & ~binary_erosion(mask, border_value=0)


def hd95_score(pred, gt):
    """pred, gt: 2D bool, 둘 다 비어 있지 않아야 함. 단위: 픽셀. MedPy 방식."""
    sp, sg = _surface(pred), _surface(gt)
    d_to_gt = distance_transform_edt(~sg)[sp]       # pred 표면 -> GT 표면
    d_to_pred = distance_transform_edt(~sp)[sg]     # GT 표면 -> pred 표면
    return float(max(np.percentile(d_to_gt, 95), np.percentile(d_to_pred, 95)))


def binary_metrics(pred, gt, rules=None):
    """
    이미지 한 장의 Dice / IoU / HD95. pred, gt: 2D (또는 [1,H,W]) 배열, 0/1 또는 bool.
    반환: dict(dice, iou, hd95, gt_area_ratio, pred_area_ratio, pred_empty, gt_empty)
    빈 마스크 처리는 파일 맨 위 규칙을 따른다.
    """
    rules = rules or EvalRules()
    pred = np.asarray(pred).squeeze().astype(bool)
    gt = np.asarray(gt).squeeze().astype(bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(f"pred/gt 모양이 다르거나 2D가 아님: {pred.shape} vs {gt.shape}")
    n = pred.size
    ps, gs = int(pred.sum()), int(gt.sum())
    out = {"gt_area_ratio": gs / n, "pred_area_ratio": ps / n, "pred_empty": ps == 0, "gt_empty": gs == 0}

    if ps == 0 and gs == 0:                          # 종양 없음을 맞춤
        out.update(dice=1.0, iou=1.0, hd95=0.0)
    elif ps == 0 or gs == 0:                         # 한쪽만 비어 있음
        h = rules.hd95_empty
        pen = math.hypot(*pred.shape) if h == "max_penalty" else (float("nan") if h == "nan" else float(h))
        out.update(dice=rules.empty_dice, iou=rules.empty_iou, hd95=pen)
    else:
        inter = int((pred & gt).sum())
        out.update(dice=2.0 * inter / (ps + gs), iou=inter / (ps + gs - inter), hd95=hd95_score(pred, gt))
    return out


# ---------------------------------------------------------------- 모델 평가
@torch.no_grad()
def evaluate_model(model, loader, device, rules=None):
    """
    loader: SegDataset(split V 또는 T, mode='gt')의 DataLoader. 배치 키 image, mask, image_id.
    반환: 이미지별 DataFrame (image_id, dice, iou, hd95, gt_area_ratio, pred_area_ratio,
                              pred_empty, gt_empty)
    """
    rules = rules or EvalRules()
    rows = []
    for b in loader:
        x = b["image"].to(device)
        _, mask = predict_mask(model, x, rules.threshold)       # 추론 + 이진화는 unet.py와 동일
        preds = mask.cpu().numpy() > 0.5
        gts = b["mask"].numpy() > 0.5
        for aid, pr, gt in zip(b["image_id"], preds, gts):
            m = binary_metrics(pr, gt, rules)
            m["image_id"] = aid
            rows.append(m)
    cols = ["image_id", "dice", "iou", "hd95", "gt_area_ratio", "pred_area_ratio", "pred_empty", "gt_empty"]
    return pd.DataFrame(rows)[cols]


def _agg(df):
    d = {"n": int(len(df)), "n_pred_empty": int(df.pred_empty.sum()), "n_gt_empty": int(df.gt_empty.sum())}
    for m in METRICS:
        d[f"{m}_mean"] = float(np.nanmean(df[m])) if df[m].notna().any() else float("nan")
        d[f"{m}_std"] = float(np.nanstd(df[m], ddof=1)) if df[m].notna().sum() > 1 else float("nan")
        d[f"{m}_median"] = float(np.nanmedian(df[m])) if df[m].notna().any() else float("nan")
    d["n_hd95_nan"] = int(df.hd95.isna().sum())
    return d


def summarize(df):
    """전체 요약. (표준편차는 이미지 간 편차이며, 시드 간 변동성이 아님)"""
    return {"overall": _agg(df)}

# ---------------------------------------------------------------- 도달률 / 회복 비율 (정의는 G0에서 확정)
def reach_rate(dice_method, dice_full):
    """U-Net 100% 대비 도달률 = 방법의 Dice / U-Net 100%의 Dice (시드 평균 Dice끼리)."""
    return float(dice_method / dice_full) if dice_full > 0 else float("nan")


def recovery_ratio(dice_method, dice_base, dice_full):
    """회복 비율 = (방법 - U-Net p%) / (U-Net 100% - U-Net p%). 기준선과 100% 격차 중 얼마나 메웠는가."""
    gap = dice_full - dice_base
    return float((dice_method - dice_base) / gap) if gap > 1e-8 else float("nan")


# ---------------------------------------------------------------- 체크포인트 평가
def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)     # 우리 팀이 만든 파일만 불러올 것
    meta = ck["meta"]
    cfg = meta["cfg"]
    model = build_model(cfg.get("model") or {}).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, meta


def evaluate_checkpoint(ckpt_path, split="V", allow_test=False, device="cpu", batch_size=16,
                        num_workers=2, rules=None, config_path=None):
    from torch.utils.data import DataLoader
    from datasets.dataset import SegDataset

    model, meta = load_checkpoint(ckpt_path, device)
    if split == "T" and meta.get("overfit_check"):
        raise SystemExit("overfit 확인용 체크포인트는 T로 평가할 수 없습니다.")
    if rules is None:                                # 평가 규칙은 "현재" yaml 기준 (모든 방법에 동일하게 적용)
        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        rules = EvalRules.from_cfg(load_yaml_strict(cfg_path))
    img_size = int(meta["cfg"]["data"]["image_size"])      # 입력 크기는 학습 때와 같아야 하므로 체크포인트 기준
    ds = SegDataset(split, mode="gt", image_size=img_size, allow_test=allow_test)   # T는 allow_test 없으면 에러
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    df = evaluate_model(model, loader, torch.device(device), rules)
    return df, summarize(df), meta


# ---------------------------------------------------------------- 자체 점검
def _selftest():
    r = EvalRules()
    H = 64

    def sq(y, x, s=10):
        m = np.zeros((H, H), bool)
        m[y:y + s, x:x + s] = True
        return m

    a = sq(20, 20)
    m = binary_metrics(a, a, r)
    assert m["dice"] == 1.0 and m["iou"] == 1.0 and m["hd95"] == 0.0
    print("[OK] 완벽한 예측: Dice=IoU=1, HD95=0")

    # 겹침이 절반: 10x10 두 개를 5칸 이동 -> inter=50, Dice=100/200=0.5, IoU=50/150
    m = binary_metrics(sq(20, 25), a, r)
    assert abs(m["dice"] - 0.5) < 1e-9 and abs(m["iou"] - 1 / 3) < 1e-9, m
    print("[OK] 손 계산 Dice=0.5, IoU=1/3 일치")

    # 3칸 평행이동 -> HD95 = 3 근처
    m = binary_metrics(sq(20, 23), a, r)
    assert 2.5 <= m["hd95"] <= 3.5, m["hd95"]
    print(f"[OK] 3픽셀 이동 HD95 = {m['hd95']:.2f}")

    # 완전히 떨어진 두 정사각형: 이동 거리 = 30 (표면 간 최단거리 20~)
    m = binary_metrics(sq(20, 50, 8), a, r)
    assert m["hd95"] > 20 and m["dice"] == 0.0
    print(f"[OK] 떨어진 경우 Dice=0, HD95={m['hd95']:.1f}")

    # 빈 예측 처리
    e = np.zeros((H, H), bool)
    m = binary_metrics(e, a, r)
    assert m["dice"] == 0.0 and m["iou"] == 0.0 and abs(m["hd95"] - math.hypot(H, H)) < 1e-9 and m["pred_empty"]
    m = binary_metrics(e, a, EvalRules(hd95_empty="nan"))
    assert math.isnan(m["hd95"])
    m = binary_metrics(e, a, EvalRules(hd95_empty=50))
    assert m["hd95"] == 50.0
    m = binary_metrics(e, e, r)
    assert m["dice"] == 1.0 and m["hd95"] == 0.0 and m["gt_empty"]
    m = binary_metrics(a, e, r)
    assert m["dice"] == 0.0
    print("[OK] 빈 예측/빈 GT 처리 (max_penalty / nan / 숫자)")

    # 입력 모양: [1,H,W], float 0/1 허용
    m = binary_metrics(a[None].astype("float32"), a.astype("float32"), r)
    assert m["dice"] == 1.0
    print("[OK] [1,H,W]·float 입력 허용")

    # 실제 yaml 형식 파싱 (empty_prediction이 dict)
    rr = EvalRules.from_cfg({"eval": {"threshold": 0.5, "empty_prediction": {"dice": 0, "iou": 0, "hd95": "max_penalty"}}})
    assert rr.hd95_empty == "max_penalty" and rr.empty_dice == 0.0 and rr.empty_iou == 0.0
    print("[OK] yaml 형식(empty_prediction dict) 파싱")

    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("eval:\n  threshold: 0.5\neval:\n  metrics: [dice]\n")
    try:
        load_yaml_strict(tf.name)
        raise AssertionError("중복 키가 막히지 않음")
    except SystemExit as ex:
        assert "중복" in str(ex)
    finally:
        os.unlink(tf.name)
    print("[OK] yaml 중복 키 차단")

    # 평균 집계에서 nan HD95 제외 + 개수 보고
    df = pd.DataFrame([binary_metrics(a, a, EvalRules(hd95_empty="nan")),
                       binary_metrics(e, a, EvalRules(hd95_empty="nan"))])
    s = summarize(df)
    assert s["overall"]["n_hd95_nan"] == 1 and s["overall"]["dice_mean"] == 0.5 and s["overall"]["n_pred_empty"] == 1
    print("[OK] summarize: nan 제외 평균 + 개수 보고")

    assert abs(reach_rate(0.68, 0.85) - 0.8) < 1e-9
    assert abs(recovery_ratio(0.67, 0.61, 0.85) - 0.25) < 1e-9
    print("[OK] 도달률 / 회복 비율")

    # pseudo-mask manifest 경로
    R = "/nfs/team/pseudo_masks"
    assert str(pseudo_manifest_path("unet", 5, 0, "V")) == f"{R}/unet/p05_seed0/V/manifest.csv"
    assert str(pseudo_manifest_path("medsam", 10, 1, "U")) == f"{R}/medsam/p10_seed1/U/manifest.csv"
    assert str(pseudo_manifest_path("medsam-multi", 5, 2, "U", 0.1, 1.5)) == f"{R}/medsam_multi/p05_seed2/r0.1_m1.5/U/manifest.csv"
    for bad in (dict(method="medsam-multi"), dict(method="unet", min_component_ratio=0.1), dict(method="foo")):
        try:
            pseudo_manifest_path(p=5, seed=0, split="V", **bad)
            raise AssertionError("잘못된 인자가 막히지 않음")
        except ValueError:
            pass
    print("[OK] pseudo-mask manifest 경로")

    # 모델 경로: 작은 모델로 evaluate_model이 돌아가는지
    from torch.utils.data import DataLoader, Dataset

    class Toy(Dataset):
        def __len__(self): return 4
        def __getitem__(self, i):
            mk = torch.zeros(1, 32, 32); mk[0, 8:16, 8:16] = 1
            return {"image": torch.rand(1, 32, 32), "mask": mk, "has_mask": True, "image_id": f"toy{i}"}

    model = build_model({"base_channels": 8}, seed=0)
    model.train()
    df = evaluate_model(model, DataLoader(Toy(), batch_size=2), torch.device("cpu"))
    assert len(df) == 4 and model.training and df.image_id.tolist() == [f"toy{i}" for i in range(4)]
    print("[OK] evaluate_model: 이미지별 행, 모델 train 상태 보존")


def parse_args():
    ap = argparse.ArgumentParser(description="공통 평가 (Dice, IoU, HD95)")
    ap.add_argument("--tag", default="unet")
    ap.add_argument("--p", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ckpt", default=None, help="체크포인트 경로 직접 지정 (없으면 tag/p/seed로 찾음)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="평가 규칙(eval)을 읽을 yaml")
    ap.add_argument("--split", default="V", choices=["V", "T"])
    ap.add_argument("--allow_test", action="store_true", help="T 평가 허가 (S11, G7 통과 후에만)")
    ap.add_argument("--out", default=None, help="결과 저장 폴더 (기본: NFS/eval/{split}/)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.selftest:
        _selftest()
        return
    if args.ckpt:
        ckpt = Path(args.ckpt)
    else:
        if args.p is None or args.seed is None:
            raise SystemExit("--ckpt 또는 (--p 와 --seed)가 필요합니다.")
        name = f"{args.tag}_p{args.p:02d}"          # p=100이면 자연히 "_p100"
        ckpt = NFS_PATH / "checkpoints" / name / f"seed{args.seed}.pt"
    if not ckpt.exists():
        raise SystemExit(f"체크포인트 없음: {ckpt}")

    df, summ, meta = evaluate_checkpoint(ckpt, args.split, args.allow_test, args.device, args.batch_size,
                                       config_path=args.config)
    out_dir = Path(args.out) if args.out else NFS_PATH / "eval" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.tag}_p{args.p:02d}_seed{args.seed}_per_image.csv", index=False)
    summ["ckpt"] = str(ckpt)
    summ["meta"] = {k: meta.get(k) for k in ("tag", "p", "seed", "iterations", "n_L", "n_U", "pseudo_csv_sha256")}
    with open(out_dir / f"{args.tag}_p{args.p:02d}_seed{args.seed}_summary.json", "w") as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)

    o = summ["overall"]
    print(f"{args.tag} [{args.split}] n={o['n']}  Dice {o['dice_mean']:.4f}  IoU {o['iou_mean']:.4f}  HD95 {o['hd95_mean']:.2f}px  "
          f"(빈 예측 {o['n_pred_empty']}, GT 비어 있음 {o['n_gt_empty']})")
    print(f"저장: {out_dir}")


if __name__ == "__main__":
    main()