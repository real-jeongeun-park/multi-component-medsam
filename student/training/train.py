"""
student/training/train.py

모든 방법(U-Net 100%, U-Net p%, Self-training, Proposed, ...)이 공유하는 단일 학습 스크립트.
방법은 --tag 와 --pseudo_csv 로만 구분되고, 학습 조건은 experiment_config.yaml 한 곳에서 온다.

고정 규칙 (계획서 7번, experiment_config.yaml)
- 고정 iteration, early stopping 없음
- 마지막 체크포인트(seed{n}.pt)와 V Dice 최고 체크포인트(seed{n}_best.pt)를 함께 저장 (best는 --no_best로 끔)
- 매 실행마다 모델을 새로 만든다 (reinit_student). 같은 seed면 초기 가중치가 모든 방법에서 동일
- V는 학습 모니터링 및 best 체크포인트 선택에만 사용한다
- T는 이 스크립트에서 절대 읽지 않는다

사용 예
  # U-Net 100% / p% 기준선 (L의 GT만 사용)
  python student/training/train.py --tag unet --p 100 --seed 0
  python student/training/train.py --tag unet --p 5 --seed 0

  # Self-training / MedSAM / Proposed (L의 GT + U의 pseudo-mask)
  # --pseudo_source만 주면 pseudo manifest 경로가 p, seed(, r, m)로 자동으로 정해진다.
  python student/training/train.py --p 5 --seed 0 --pseudo_source unet
  python student/training/train.py --p 5 --seed 0 --pseudo_source medsam
  python student/training/train.py --p 1 --seed 0 --pseudo_source medsam-multi \
  --min_component_ratio 0.05 --box_expand_ratio 0.3

  pseudo manifest 경로 규칙 (항상 U split. {root}는 --pseudo_root, 기본 /nfs/team/pseudo_masks):
    unet         : {root}/unet/p{p:02d}_seed{seed}/U/manifest.csv
    medsam       : {root}/medsam/p{p:02d}_seed{seed}/U/manifest.csv
    medsam-multi : {root}/medsam_multi/p{p:02d}_seed{seed}/r{r:g}_m{m:g}/U/manifest.csv

  --pseudo_source를 쓰면 아래 값은 생략했을 때 자동으로 채워진다 (직접 주면 그 값을 쓴다).
    --tag           : unet -> self_training, medsam -> medsam,
                      medsam-multi -> medsam_multi_r{r:g}_m{m:g}
    --pseudo_filter : p={p} seed={seed}  (medsam은 pseudo_mask_status=success도 추가)

  # 경로를 직접 지정하고 싶을 때는 기존처럼 --pseudo_csv를 쓴다 (--pseudo_source와 함께 쓸 수 없다)
  python student/training/train.py --tag self_training --p 5 --seed 0 \
  --pseudo_csv pseudo_masks/p05_seed0.csv --pseudo_filter p=5 seed=0

"""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import sys
import time
import tempfile
from pathlib import Path

NFS_PATH = Path("/nfs/team")

PROJ = Path(__file__).resolve().parents[2]  # /workspace/project
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ)) 

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from datasets.dataset import SegDataset, build_student_train
from models.unet import PRED_THRESHOLD, build_model, count_parameters
from student.training.losses import BCEDiceLoss, dice_score_per_image

VALID_P = (1, 5, 10, 100)
STRENGTH_KEYS = ("rotate_limit", "brightness", "contrast")
DEFAULT_TRAINING = {"weight_decay": 0.0, "lr_schedule": "cosine", "num_workers": 2}

# ---------------------------------------------------------------- 설정 처리
def fill_defaults(cfg):
    """yaml에 없는 보조 항목을 채운다. null(S1에서 결정)인 핵심 항목은 건드리지 않는다."""
    cfg = copy.deepcopy(cfg) if cfg else {}
    for sec in ("data", "training", "eval"):
        if cfg.get(sec) is None:
            cfg[sec] = {}
    t = cfg["training"]
    for k, v in DEFAULT_TRAINING.items():
        if t.get(k) is None:
            t[k] = v
    if t.get("loss_weight") is None:
        t["loss_weight"] = {"bce": 1.0, "dice": 1.0}
    aug = t.get("augmentation") or {}
    if aug.get("types") is None:
        aug["types"] = []
    strength = aug.get("strength") or {}
    for k in STRENGTH_KEYS:
        strength.setdefault(k, None)
    aug["strength"] = strength
    t["augmentation"] = aug
    if cfg["eval"].get("threshold") is None:
        cfg["eval"]["threshold"] = PRED_THRESHOLD
    return cfg


def apply_overrides(cfg, items):
    """--set a.b.c=값 . 이미 있는 키만 바꿀 수 있다(오타가 조용히 새 키를 만들지 않도록)."""
    cfg = copy.deepcopy(cfg)
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set 형식 오류: {item!r}  (예: training.lr=0.001)")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        node = cfg
        for k in parts[:-1]:
            if not isinstance(node, dict) or not isinstance(node.get(k), dict):
                raise SystemExit(f"--set 키를 찾을 수 없음: {key}")
            node = node[k]
        if parts[-1] not in node:
            raise SystemExit(f"--set 키를 찾을 수 없음(오타?): {key}")
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def resolve_iterations(fixed_iterations, p):
    """int 하나, 또는 {p: iterations} 형태를 모두 허용한다."""
    if isinstance(fixed_iterations, dict):
        for key in (p, str(p), f"p{p}"):
            if key in fixed_iterations:
                return int(fixed_iterations[key])
        raise KeyError(p)
    return int(fixed_iterations)


def missing_keys(cfg, p):
    t, miss = cfg["training"], []
    for k in ("batch_size", "lr", "optimizer", "fixed_iterations"):
        if t.get(k) is None:
            miss.append(f"training.{k}")
    if t.get("fixed_iterations") is not None:
        try:
            resolve_iterations(t["fixed_iterations"], p)
        except KeyError:
            miss.append(f"training.fixed_iterations (p={p} 항목)")
    if cfg["data"].get("image_size") is None:
        miss.append("data.image_size")
    need = {"rotate": ["rotate_limit"], "brightness_contrast": ["brightness", "contrast"]}
    for ty in t["augmentation"]["types"]:
        for k in need.get(ty, []):
            if t["augmentation"]["strength"].get(k) is None:
                miss.append(f"training.augmentation.strength.{k}")
    return miss


def parse_filter(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--pseudo_filter 형식 오류: {it!r}  (예: p=5 seed=0)")
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out or None



PSEUDO_SOURCES = ("unet", "medsam", "medsam-multi")


def resolve_pseudo_manifest(source, p, seed, root, min_component_ratio=None, box_expand_ratio=None):
    """pseudo-mask를 만든 방법과 인자로 U split의 manifest.csv 경로를 만든다.

    unet         : {root}/unet/p{p:02d}_seed{seed}/U/manifest.csv
    medsam       : {root}/medsam/p{p:02d}_seed{seed}/U/manifest.csv
    medsam-multi : {root}/medsam_multi/p{p:02d}_seed{seed}/r{r:g}_m{m:g}/U/manifest.csv
    """
    root = Path(root).expanduser()
    run = f"p{p:02d}_seed{seed}"
    if source == "unet":
        path = root / "unet" / run / "U" / "manifest.csv"
    elif source == "medsam":
        path = root / "medsam" / run / "U" / "manifest.csv"
    elif source == "medsam-multi":
        param = f"r{min_component_ratio:g}_m{box_expand_ratio:g}"
        path = root / "medsam_multi" / run / param / "U" / "manifest.csv"
    else:
        raise ValueError(f"알 수 없는 pseudo_source: {source} ({', '.join(PSEUDO_SOURCES)})")
    return path.resolve()


def default_pseudo_tag(source, min_component_ratio=None, box_expand_ratio=None):
    """--tag를 생략했을 때 쓰는 방법 이름. 체크포인트 폴더 이름(<tag>_p01)에 쓰인다."""
    if source == "unet":
        return "self_training"
    if source == "medsam":
        return "medsam"
    return f"medsam_multi_r{min_component_ratio:g}_m{box_expand_ratio:g}"


def default_pseudo_filter(source, p, seed):
    """--pseudo_filter를 생략했을 때 쓰는 값 (parse_filter가 읽는 'k=v' 목록)."""
    items = [f"p={p}", f"seed={seed}"]
    if source == "medsam":
        # medsam manifest에서 박스가 없었던 이미지(no_mask)는 mask_path가 비어 있다
        items.append("pseudo_mask_status=success")
    return items


def resolve_pseudo_args(ap, args):
    """--pseudo_source가 있으면 pseudo_csv, tag, pseudo_filter를 자동으로 채운다."""
    ratio_flags = ("min_component_ratio", "box_expand_ratio")

    if args.pseudo_source is None:
        for flag in ratio_flags:
            if getattr(args, flag) is not None:
                ap.error(f"--{flag}는 --pseudo_source medsam-multi와 함께 써야 합니다.")
        if args.tag is None:
            args.tag = "unet"
        return

    if args.pseudo_csv is not None:
        ap.error("--pseudo_source와 --pseudo_csv는 함께 쓸 수 없습니다 "
                 "(경로를 직접 지정하려면 --pseudo_csv만 쓰세요).")
    if args.p == 100:
        ap.error("p=100에는 U가 없으므로 --pseudo_source를 쓸 수 없습니다.")

    for flag in ratio_flags:
        v = getattr(args, flag)
        if args.pseudo_source == "medsam-multi":
            if v is None:
                ap.error(f"--pseudo_source medsam-multi에는 --{flag}가 필요합니다.")
            if v < 0:
                ap.error(f"--{flag}는 0 이상이어야 합니다.")
        elif v is not None:
            ap.error(f"--{flag}는 --pseudo_source medsam-multi에서만 씁니다.")

    args.pseudo_csv = str(resolve_pseudo_manifest(
        args.pseudo_source, args.p, args.seed, args.pseudo_root,
        args.min_component_ratio, args.box_expand_ratio,
    ))
    if args.tag is None:
        args.tag = default_pseudo_tag(
            args.pseudo_source, args.min_component_ratio, args.box_expand_ratio
        )
    if not args.pseudo_filter:
        args.pseudo_filter = default_pseudo_filter(args.pseudo_source, args.p, args.seed)


def prepare_medsam_multi_manifest(pseudo_csv):
    """medsam_multi manifest를 기존 학습 파이프라인이 읽을 수 있게 정규화한다.

    pseudo_mask_status=success: mask_path 사용 (MedSAM pseudo-mask)
    pseudo_mask_status=no_mask: unet_pseudo_mask_path를 mask_path로 대체 (U-Net fallback)
    no_mask 행도 기존 pseudo_filter의 pseudo_mask_status=success 조건을 통과하도록
    임시 manifest 안에서 status를 success로 정규화한다. 원본 manifest는 수정하지 않는다.
    """
    source = Path(pseudo_csv).resolve()
    with source.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"manifest가 비어 있거나 헤더가 없습니다: {source}")
        required = {"pseudo_mask_status", "mask_path", "unet_pseudo_mask_path"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise SystemExit(
                "medsam_multi manifest 필수 열이 없습니다: " + ", ".join(sorted(missing))
            )
        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    valid_rows = []
    n_success = n_fallback = 0

    for row in rows:
        status = (row.get("pseudo_mask_status") or "").strip().lower()

        if status == "success":
            chosen = (row.get("mask_path") or "").strip()
            if not chosen:
                continue
            n_success += 1

        elif status == "no_mask":
            chosen = (row.get("unet_pseudo_mask_path") or "").strip()
            if not chosen:
                continue
            row["mask_path"] = chosen
            n_fallback += 1

        else:
            continue

        valid_rows.append(row)

    rows = valid_rows

    # 원본 manifest와 같은 디렉터리에 임시 파일을 두어 상대 경로 해석을 유지한다.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8",
            suffix=".medsam_multi_resolved.csv",
            prefix=source.stem + "_",
            dir=str(source.parent),
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return tmp_path, n_success, n_fallback


# ---------------------------------------------------------------- 재현성
def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _worker_init(_):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, seed, shuffle, num_workers, drop_last):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, generator=g, worker_init_fn=_worker_init,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------- 구성 요소
def build_transform(aug, seed):
    """이미지와 마스크에 같은 기하 변환을 적용. 종류는 yaml의 augmentation.types를 따른다."""
    types = aug["types"]
    if not types:
        return None
    import albumentations as A
    import cv2
    st, ts = aug["strength"], []
    for ty in types:
        if ty == "hflip":
            ts.append(A.HorizontalFlip(p=0.5))
        elif ty == "rotate":
            # 빈 공간은 0으로 채움 (기본값인 반사 채우기는 종양을 거울상으로 복제함)
            ts.append(A.Rotate(limit=float(st["rotate_limit"]), border_mode=cv2.BORDER_CONSTANT, p=0.5))
        elif ty == "brightness_contrast":
            ts.append(A.RandomBrightnessContrast(brightness_limit=float(st["brightness"]),
                                                 contrast_limit=float(st["contrast"]), p=0.5))
        else:
            raise ValueError(f"알 수 없는 augmentation 종류: {ty} (hflip, rotate, brightness_contrast)")
    try:
        return A.Compose(ts, seed=seed)
    except TypeError:                       # 구버전 albumentations는 seed 인자가 없음
        return A.Compose(ts)


def build_optimizer(model, t):
    name, lr, wd = str(t["optimizer"]).lower(), float(t["lr"]), float(t["weight_decay"])
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"알 수 없는 optimizer: {name} (adam, adamw, sgd)")


def build_scheduler(opt, kind, total_iters):
    if kind == "constant":
        return None
    if kind == "cosine":                    # 매 iteration마다 step, 마지막에 lr -> 0
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_iters, eta_min=0.0)
    raise ValueError(f"알 수 없는 lr_schedule: {kind} (cosine, constant)")


@torch.no_grad()
def evaluate(model, loader, device, thr):
    """V(또는 overfit 시 학습 부분집합)에서 이미지별 Dice를 계산한다."""
    was_training = model.training
    model.eval()
    dices, empty = [], 0
    for b in loader:
        x, y = b["image"].to(device), b["mask"].to(device)
        logits = model(x)
        dices.append(dice_score_per_image(logits, y, thr).cpu())
        empty += int(((torch.sigmoid(logits.float()) > thr).flatten(1).sum(1) == 0).sum())
    model.train(was_training)
    d = torch.cat(dices)
    return {"dice_mean": d.mean().item(), "dice_median": d.median().item(), "n": int(d.numel()), "empty_pred": empty}


def save_atomic(obj, path):
    """임시 파일에 먼저 쓴 뒤 교체한다. 저장 도중 끊겨도 반쯤 쓰인 체크포인트가 남지 않는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 메인
def parse_args():
    ap = argparse.ArgumentParser(description="공통 학습 스크립트")
    ap.add_argument("--tag", default=None,
                    help="방법 이름: unet / self_training / ... "
                         "(생략 시 --pseudo_source가 없으면 unet, 있으면 방법에 따라 자동)")
    ap.add_argument("--p", type=int, required=True, choices=VALID_P, help="마스크 비율(%%). 100이면 U-Net 100%%")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pseudo_csv", default=None, help="지정하면 L(GT) + U(pseudo-mask)로 학습")
    ap.add_argument("--pseudo_filter", nargs="*", default=None,
                    help="예: p=5 seed=0 (--pseudo_source를 쓰면 생략 시 자동)")
    ap.add_argument("--pseudo_source", choices=PSEUDO_SOURCES, default=None,
                    help="pseudo-mask를 만든 방법. 주면 U split의 manifest 경로가 자동으로 정해진다 "
                         "(--pseudo_csv와 함께 쓸 수 없다)")
    ap.add_argument("--pseudo_root", default=str(NFS_PATH / "pseudo_masks"),
                    help="pseudo-mask 최상위 폴더 (--pseudo_source 경로의 시작점)")
    ap.add_argument("--min_component_ratio", type=float, default=None,
                    help="--pseudo_source medsam-multi일 때 필요 (경로의 r)")
    ap.add_argument("--box_expand_ratio", type=float, default=None,
                    help="--pseudo_source medsam-multi일 때 필요 (경로의 m)")
    ap.add_argument("--config", default=str(PROJ / "configs" / "experiment_config.yaml"))
    ap.add_argument("--set", action="append", default=[], help="설정 덮어쓰기 a.b.c=값 (여러 번 가능)")
    ap.add_argument("--overfit", type=int, default=0, help="L N장으로 과적합 확인 (V 안 씀, 저장 안 함)")
    ap.add_argument("--no_best", action="store_true",
                    help="V Dice 최고 시점의 best 체크포인트를 저장하지 않는다")
    ap.add_argument("--overwrite", action="store_true", help="기존 체크포인트 덮어쓰기 허용")
    ap.add_argument("--no_deterministic", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    resolve_pseudo_args(ap, args)
    return args


def main():
    args = parse_args()
    p, seed = args.p, args.seed

    # ---- 설정
    with open(args.config) as f:
        cfg = fill_defaults(yaml.safe_load(f))
    cfg = apply_overrides(cfg, args.set)
    miss = missing_keys(cfg, p)
    if miss:
        raise SystemExit("값이 비어 있는 설정이 있습니다 (S1에서 V로 정한 뒤 yaml에 채우거나 --set 으로 지정):\n  - "
                         + "\n  - ".join(miss)
                         + "\n예: --set training.lr=0.001 --set training.fixed_iterations=3000")
    t, d_cfg = cfg["training"], cfg["data"]

    thr = float(cfg["eval"]["threshold"])
    if abs(thr - PRED_THRESHOLD) > 1e-9:
        raise SystemExit(f"eval.threshold({thr})가 models/unet.py의 PRED_THRESHOLD({PRED_THRESHOLD})와 다릅니다. 한 값으로 통일하세요.")

    seed_cfg = PROJ / "configs" / "seed_config.yaml"
    if seed_cfg.exists():
        sc = yaml.safe_load(open(seed_cfg)) or {}
        allowed = set(sc.get("seeds", [])) | set(sc.get("extra_seeds", []))
        if allowed and seed not in allowed:
            raise SystemExit(f"seed {seed}는 seed_config.yaml에 없습니다 (허용: {sorted(allowed)})")

    student = args.pseudo_csv is not None
    if student and p == 100:
        raise SystemExit("p=100에는 U가 없으므로 pseudo-mask 학습을 할 수 없습니다.")
    if student and not Path(args.pseudo_csv).exists():
        raise SystemExit(f"pseudo_csv를 찾을 수 없음: {args.pseudo_csv}")
    if args.pseudo_source:
        print(f"pseudo manifest ({args.pseudo_source}): {args.pseudo_csv}")
        print(f"  tag={args.tag}  filter={parse_filter(args.pseudo_filter)}")

    # ---- 이름·경로 (계획서: checkpoints/unet_p01/seed0.pt, unet_p100/)
    name = f"{args.tag}_p{p:02d}"          # p=100이면 자연히 "_p100"
    ckpt_path = NFS_PATH / "checkpoints" / name / f"seed{seed}.pt"
    log_path = NFS_PATH / "logs" / f"{name}_seed{seed}.csv"
    saving = (not args.overfit)
    best_enabled = bool(saving and not args.no_best)       # 기본 켜짐 (overfit 모드에서는 꺼짐)
    best_ckpt_path = ckpt_path.with_name(f"{ckpt_path.stem}_best{ckpt_path.suffix}")
    if saving and not args.overwrite:
        existing = [str(x) for x in (ckpt_path, best_ckpt_path if best_enabled else None)
                    if x is not None and x.exists()]
        if existing:
            raise SystemExit("이미 있는 체크포인트: " + ", ".join(existing) + "  (덮어쓰려면 --overwrite)")
    if args.overfit:
        print("주의: --overfit에서는 학습 subset을 Validation으로 사용하므로 best 저장은 비활성화됩니다.")

    total = resolve_iterations(t["fixed_iterations"], p)
    bs, nw = int(t["batch_size"]), int(t["num_workers"])
    device = torch.device(args.device)
    set_seed(seed, deterministic=not args.no_deterministic)

    # ---- 데이터
    img_size = int(d_cfg["image_size"])
    if args.overfit:
        full = SegDataset("P", seed=seed, p=p, role="L", mode="gt", image_size=img_size)
        train_ds = Subset(full, list(range(min(args.overfit, len(full)))))
        val_ds = train_ds
        n_L, n_U = len(train_ds), 0
    else:
        kw = dict(transform=build_transform(t["augmentation"], seed), image_size=img_size)
        if student:
            pseudo_filter = parse_filter(args.pseudo_filter) or {}

            # medsam_multi는 행별 status에 따라 MedSAM mask 또는 U-Net fallback을 사용한다.
            resolved_manifest = None
            if args.pseudo_source == "medsam-multi" or "medsam_multi" in args.tag:
                resolved_manifest, n_medsam, n_unet_fallback = prepare_medsam_multi_manifest(
                    args.pseudo_csv
                )
                print(
                    f"  medsam_multi manifest: MedSAM mask={n_medsam}, "
                    f"U-Net fallback={n_unet_fallback}"
                )

            try:
                train_ds = build_student_train(
                    seed,
                    p,
                    str(resolved_manifest) if resolved_manifest is not None else args.pseudo_csv,
                    pseudo_filter,
                    **kw
                )
            finally:
                if resolved_manifest is not None:
                    resolved_manifest.unlink(missing_ok=True)

            n_L, n_U = len(train_ds.datasets[0]), len(train_ds.datasets[1])
        else:
            train_ds = SegDataset("P", seed=seed, p=p, role="L", mode="gt", **kw)
            n_L, n_U = len(train_ds), 0
        val_ds = SegDataset("V", mode="gt", image_size=img_size)       # T는 읽지 않는다

    train_loader = make_loader(train_ds, bs, seed, True, nw, drop_last=len(train_ds) > bs)
    val_loader = make_loader(val_ds, bs, seed, False, nw, drop_last=False)

    # ---- 모델·손실·최적화 (모델은 매번 새로 만든다)
    model = build_model(cfg.get("model") or {}, seed=seed).to(device)
    lw = t["loss_weight"]
    criterion = BCEDiceLoss(bce_weight=float(lw["bce"]), dice_weight=float(lw["dice"]))
    opt = build_optimizer(model, t)
    sched = build_scheduler(opt, t["lr_schedule"], total)

    print(f"[{name} seed{seed}] iterations={total} batch={bs} lr={t['lr']} opt={t['optimizer']} "
          f"sched={t['lr_schedule']} aug={t['augmentation']['types'] or '없음'}")
    print(f"  L={n_L} U(pseudo)={n_U} V={'(overfit 부분집합)' if args.overfit else len(val_ds)} "
          f"image_size={img_size} params={count_parameters(model):,} device={device}")

    # ---- 학습 루프
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="") as log_f:
        writer = csv.DictWriter(
            log_f,
            fieldnames=[
                "epoch",
                "iter",
                "train_loss",
                "val_dice_mean",
                "val_dice_median",
                "val_empty_pred",
                "lr",
                "sec",
            ],
        )
        writer.writeheader()

        model.train()

        steps_per_epoch = len(train_loader)

        if steps_per_epoch <= 0:
            raise RuntimeError(
                "train_loader가 비어 있습니다. "
                "학습 데이터와 batch_size를 확인하세요."
            )

        batches = infinite(train_loader)
        run_loss = 0.0
        run_n = 0
        t0 = time.time()
        final = None
        best_val_dice = float("-inf")
        best_iter = None
        best_epoch = None
        best_state = None

        for it in range(1, total + 1):

            # -------------------------
            # 1. Training
            # -------------------------
            b = next(batches)

            x = b["image"].to(device, non_blocking=True)
            y = b["mask"].to(device, non_blocking=True)

            loss = criterion(model(x), y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"iteration {it}에서 loss가 {loss.item()}입니다. "
                    "lr을 낮추거나 데이터를 확인하세요."
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # Scheduler는 기존처럼 iteration마다 업데이트
            if sched is not None:
                sched.step()

            run_loss += loss.item()
            run_n += 1

            # -------------------------
            # 2. Epoch 계산
            # -------------------------
            epoch = it / steps_per_epoch

            # 한 epoch가 끝났거나 마지막 iteration이면 Validation
            is_epoch_end = (it % steps_per_epoch == 0)
            is_final_iter = (it == total)

            if is_epoch_end or is_final_iter:

                # -------------------------
                # 3. Validation
                # -------------------------
                ev = evaluate(model, val_loader, device, thr)

                row = {
                    "epoch": round(epoch, 3),
                    "iter": it,
                    "train_loss": round(run_loss / run_n, 5),
                    "val_dice_mean": round(ev["dice_mean"], 5),
                    "val_dice_median": round(ev["dice_median"], 5),
                    "val_empty_pred": ev["empty_pred"],
                    "lr": f"{opt.param_groups[0]['lr']:.2e}",
                    "sec": int(time.time() - t0),
                }

                writer.writerow(row)
                log_f.flush()

                print(
                    f"  epoch {epoch:.2f} | "
                    f"it {it:>6}/{total} | "
                    f"loss {row['train_loss']:.4f} | "
                    f"V Dice {row['val_dice_mean']:.4f} | "
                    f"median {row['val_dice_median']:.4f} | "
                    f"빈 예측 {ev['empty_pred']}/{ev['n']}"
                )

                # 다음 로그 구간의 loss를 새로 계산
                run_loss = 0.0
                run_n = 0
                final = ev

                # Validation Dice Mean이 이전 최고값보다 높으면 best 가중치를 보관
                # 동점이면 먼저 달성한 체크포인트를 유지한다.
                if best_enabled and ev["dice_mean"] > best_val_dice:
                    best_val_dice = ev["dice_mean"]
                    best_iter = it
                    best_epoch = round(epoch, 3)
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                    # 갱신될 때마다 바로 파일에 쓴다 (학습이 중간에 끊겨도 best가 남는다).
                    # 학습이 끝나면 아래에서 전체 meta로 다시 쓰며, 그때까지는 complete=False로 표시한다.
                    save_atomic({"model": best_state,
                                 "meta": {"tag": args.tag, "p": p, "seed": seed, "checkpoint_type": "best",
                                          "complete": False,
                                          "selected_val": {"dice_mean": best_val_dice, "iter": best_iter,
                                                           "epoch": best_epoch}}},
                                best_ckpt_path)
                    print(f"  ★ best 갱신 -> {best_ckpt_path.name} (V Dice {best_val_dice:.4f}, iter {it})")

    # ---- 체크포인트 저장: last는 기존 경로, best는 선택 옵션
    meta = {
        "tag": args.tag, "p": p, "seed": seed, "iterations": total, "n_L": n_L, "n_U": n_U,
        "pseudo_csv": args.pseudo_csv, "pseudo_csv_sha256": sha256_file(args.pseudo_csv) if student else None,
        "pseudo_filter": parse_filter(args.pseudo_filter) if student else None,
        "pseudo_source": args.pseudo_source,
        "min_component_ratio": args.min_component_ratio, "box_expand_ratio": args.box_expand_ratio,
        "final_val": final,
        "best_val_dice_mean": best_val_dice if best_iter is not None else None,
        "best_iter": best_iter, "best_epoch": best_epoch,
        "best_selection_metric": "val_dice_mean" if best_iter is not None else None,
        "overfit_check": bool(args.overfit), "cfg": cfg,
        "params": count_parameters(model), "torch": torch.__version__, "seconds": int(time.time() - t0),
    }
    if saving:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        # 마지막 iteration 모델
        save_atomic({"model": model.state_dict(), "meta": meta}, ckpt_path)
        with open(ckpt_path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
        print(f"last 저장: {ckpt_path}")

        # Validation Dice Mean 최고 모델
        if best_enabled:
            if best_state is None:
                raise RuntimeError("best 체크포인트를 저장할 Validation 결과가 없습니다.")
            best_meta = dict(meta)
            best_meta["checkpoint_type"] = "best"
            best_meta["complete"] = True
            best_meta["selected_val"] = {
                "dice_mean": best_val_dice,
                "iter": best_iter,
                "epoch": best_epoch,
            }
            save_atomic({"model": best_state, "meta": best_meta}, best_ckpt_path)
            with open(best_ckpt_path.with_suffix(".json"), "w") as f:
                json.dump(best_meta, f, indent=2, ensure_ascii=False, default=str)
            print(f"best 저장: {best_ckpt_path} (V Dice {best_val_dice:.5f}, iter {best_iter})")
    else:
        print("overfit 확인 모드: 체크포인트를 저장하지 않았습니다.")
    print(f"FINAL  {name} seed{seed}  V Dice {final['dice_mean']:.4f}  (빈 예측 {final['empty_pred']}/{final['n']})")


if __name__ == "__main__":
    main()