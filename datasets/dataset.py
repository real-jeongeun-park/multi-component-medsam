import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset

PROJ = "/workspace/project"
MANIFEST = f"{PROJ}/configs/split_manifest.csv"
IMG_DIR = f"{PROJ}/data/images"
MASK_DIR = f"{PROJ}/data/masks"


class GTAccessError(RuntimeError):
    """허용되지 않은 GT 접근 (U의 GT, 허가 없는 T 등)"""


class SegDataset(Dataset):
    """
    split : "V" | "P" | "T"
    P는 seed, p, role("L" 또는 "U")을 반드시 지정
    mode  : "gt"         -> GT 마스크 반환 (L, V, T만 가능)
            "pseudo"     -> pseudo-mask 반환 (U만 가능, pseudo_csv 필요)
            "image_only" -> 이미지만 반환 (U의 박스 예측용). mask는 0으로 채움
    pseudo_csv : 열 image_id, mask_path 필수. B, C가 생성한 공통 형식 파일
    pseudo_filter : 예 {"p": 10, "seed": 0} (csv에 있는 열만 적용)
    transform : albumentations 스타일 transform(image=, mask=) -> dict
    """

    def __init__(self, split, seed=None, p=None, role=None, mode="gt",
                 pseudo_csv=None, pseudo_filter=None, transform=None,
                 image_size=None, allow_test=False, manifest=MANIFEST):

        """
        데이터 목록을 준비하고 규칙을 검사한다.
        manifest에서 어떤 이미지를 쓸지 고르고,
        U의 GT 요청이나 허가 없는 T 접근이면 여기서 에러를 낸다
        """

        assert split in ("V", "P", "T")
        assert mode in ("gt", "pseudo", "image_only")
        if split == "T" and not allow_test:
            raise GTAccessError("T는 최종 평가(S11, G7 통과 후)에만 사용. allow_test=True를 명시하세요.")

        df = pd.read_csv(manifest)
        df = df[df.split == split]

        if split == "P":
            if seed is None or p is None:
                raise ValueError("P는 seed와 p를 지정해야 합니다.")
            if int(p) == 100:                      # U-Net 100%: P 전체가 L (U 없음)
                if role not in (None, "L"):
                    raise ValueError("p=100에는 U가 없습니다.")
                role = "L"
            else:
                col = f"role_seed{seed}_p{int(p):02d}"
                if col not in df.columns:
                    raise ValueError(f"manifest에 {col} 열이 없습니다.")
                if role is None:
                    if mode != "image_only":
                        raise GTAccessError("P 전체(L+U)를 role 없이 GT/pseudo 모드로 읽을 수 없습니다.")
                else:
                    assert role in ("L", "U")
                    df = df[df[col] == role]
        else:
            if mode == "pseudo" or role is not None:
                raise ValueError("V/T에는 pseudo 모드나 role을 쓰지 않습니다.")

        # ---- GT 격리 규칙 ----
        if role == "U" and mode == "gt":
            raise GTAccessError("U의 GT는 읽을 수 없습니다. mode='pseudo' 또는 'image_only'를 쓰세요.")
        if mode == "pseudo" and role != "U":
            raise ValueError("pseudo 모드는 role='U'에서만 사용합니다.")

        self.pseudo = {}
        if mode == "pseudo":
            if pseudo_csv is None:
                raise ValueError("pseudo 모드에는 pseudo_csv가 필요합니다.")
            pdf = pd.read_csv(pseudo_csv)
            for k, v in (pseudo_filter or {}).items():
                if k in pdf.columns:
                    pdf = pdf[pdf[k] == v]
            assert pdf.image_id.is_unique, "pseudo_csv에 image_id 중복이 있습니다."
            self.pseudo = dict(zip(pdf.image_id, pdf.mask_path))
            n_before = len(df)
            df = df[df.anon_id.isin(self.pseudo.keys())]      # 마스크가 없는/제외된 이미지는 빠짐
            print(f"[SegDataset] U {n_before}장 중 pseudo-mask 있는 {len(df)}장 사용")

        self.ids = df.anon_id.tolist()
        self.split, self.role, self.mode = split, role, mode
        self.transform, self.image_size = transform, image_size

    def __len__(self):
        return len(self.ids)

    # ---------- 경로 ----------
    def _gt_path(self, aid):

        """
        정답 마스크 파일 경로를 알려 준다. 
        U면 에러(이중 안전장치),
        아니면 data/masks/{anon_id}.png
        """

        if self.role == "U":
            raise GTAccessError(f"U의 GT 접근 시도: {aid}")
        path = f"{MASK_DIR}/{aid}.png"
        if not os.path.exists(path):
            raise FileNotFoundError(f"마스크 없음(깨진 링크): {aid}")
        return path

    def _pseudo_path(self, aid):

        """
        pseudo-mask 파일 경로를 알려 준다.
        B, C가 만든 csv에서 찾는다
        """

        path = self.pseudo[aid]
        return path if os.path.isabs(path) else f"{PROJ}/{path}"

    # ---------- 로딩 ----------
    def _load(self, path, is_mask):

        """
        이미지 파일 하나를 읽어서 숫자 배열로 바꾼다.
        이미지는 /255로 0~1, 마스크는 >=248으로 0/1로 만든다
        """

        img = Image.open(path).convert("L")
        if self.image_size and img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size),
                             Image.NEAREST if is_mask else Image.BILINEAR)
        arr = np.array(img)
        return (arr >= 248).astype("float32") if is_mask else arr.astype("float32") / 255.0   # div255

    def __getitem__(self, i):

        """
        데이터 1개를 꺼내 주는 함수
        이미지와 마스크를 읽고,
        증강을 적용하고,
        텐서로 묶어서 돌려준다
        """

        aid = self.ids[i]
        image = self._load(f"{IMG_DIR}/{aid}.jpg", is_mask=False)

        if self.mode == "image_only":
            mask, has_mask = np.zeros_like(image), False
        else:
            path = self._gt_path(aid) if self.mode == "gt" else self._pseudo_path(aid)
            mask, has_mask = self._load(path, is_mask=True), True

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        return {
            "image": torch.as_tensor(image).float().reshape(1, *image.shape[-2:]),
            "mask": torch.as_tensor(mask).float().reshape(1, *mask.shape[-2:]),
            "has_mask": has_mask,
            "image_id": aid,
        }


def get_train_transform(rotate_limit, brightness=0.1, contrast=0.1):
    """강도(rotate_limit 등)는 S1에서 V로 결정한 값을 넣습니다."""
    import albumentations as A
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=rotate_limit, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=brightness, contrast_limit=contrast, p=0.5),
    ])


def build_student_train(seed, p, pseudo_csv, pseudo_filter=None, **kw):
    """Student 학습용: L(GT) + U(pseudo-mask)"""
    L = SegDataset("P", seed, p, "L", mode="gt", **kw)
    U = SegDataset("P", seed, p, "U", mode="pseudo", pseudo_csv=pseudo_csv,
                   pseudo_filter=pseudo_filter, **kw)
    return ConcatDataset([L, U])


if __name__ == "__main__":
    # 동작 확인용 (python datasets/dataset.py)
    L = SegDataset("P", seed=0, p=5, role="L", mode="gt")
    V = SegDataset("V", mode="gt")
    U = SegDataset("P", seed=0, p=5, role="U", mode="image_only")
    print("L:", len(L), "V:", len(V), "U:", len(U))
    x = L[0]; print(x["image"].shape, x["mask"].shape, x["image"].max().item(), x["image_id"])
    for name, fn in [("U GT", lambda: SegDataset("P", 0, 5, "U", mode="gt")),
                     ("T 무허가", lambda: SegDataset("T", mode="gt"))]:
        try:
            fn(); print(f"[실패] {name}가 막히지 않음")
        except GTAccessError as e:
            print(f"[OK] {name} 차단:", e)