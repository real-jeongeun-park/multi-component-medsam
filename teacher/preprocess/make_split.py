import os, zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------- 설정 ----------------
SPLIT_SEED = 1234                    # V 분할과 익명 ID 순서. 전체 실험에서 고정
SEEDS = [0, 1, 2, 3, 4]
PS = [1, 5, 10, 25]

PROJ = "/workspace/project"
ZIP = "/nfs/team/datasets/archive.zip"
DATA_ROOT = "/workspace/data/brics2025"   # 이미지 압축을 푼 위치 (아직 안 풀었으면 심볼릭 링크만 건너뜀)

# ---------------- 1. manifest 읽기 ----------------

m = pd.read_csv(f"/workspace/project/data/manifest.csv")
for c in ["relative_path", "linked_image"]:
    m[c] = m[c].astype(str).str.replace("\\", "/", regex=False)
is_mask = m.is_mask.astype(str).str.upper() == "TRUE"

seg = m[(m.task == "segmentation") & ~is_mask].copy()
seg["image_id"] = seg["filename"].str.replace(".jpg", "", regex=False)
seg["tumor"] = seg["tumor_code"]
seg["plane"] = seg["plane_code"]
seg["is_test"] = seg["split"] == "test"

# ---------------- 2. 마스크 경로 붙이기 ----------------
masks = (m[(m.task == "segmentation") & is_mask][["linked_image", "relative_path"]]
         .rename(columns={"relative_path": "mask_path"}))
seg = seg.merge(masks, left_on="relative_path", right_on="linked_image", how="left")
seg = seg.reset_index(drop=True)
print("마스크 없는 이미지 수:", seg.mask_path.isna().sum())   # 0이어야 함
assert seg.mask_path.notna().all(), "마스크 짝이 안 맞는 이미지가 있음"

# ---------------- 3. 층 / V,P,T 분할 ----------------
seg["strata"] = seg["tumor"].astype(str) + "_" + seg["plane"].astype(str)
print(seg.groupby(["is_test", "strata"]).size())

trainval = seg[~seg.is_test]
_, V_idx = train_test_split(trainval.index, test_size=200,
                            stratify=trainval["strata"], random_state=SPLIT_SEED)
seg["split"] = "P"
seg.loc[V_idx, "split"] = "V"
seg.loc[seg.is_test, "split"] = "T"

# ---------------- 4. 시드별 L/U (중첩 보장) ----------------
Pdf = seg[seg.split == "P"]
for s in SEEDS:
    shuffled = Pdf.sample(frac=1, random_state=s)               # P 전체를 시드로 섞기
    rank = shuffled.groupby("strata").cumcount()                # 층 안에서의 순번
    n = shuffled.groupby("strata")["image_id"].transform("count")
    for p in PS:
        col = f"role_seed{s}_p{p:02d}"
        k = (n * p / 100).round().astype(int)                   # 층별 L 개수
        seg[col] = ""
        seg.loc[shuffled.index, col] = "U"
        seg.loc[shuffled.index[(rank < k).values], col] = "L"

# ---------------- 5. 익명 ID ----------------
perm = np.random.RandomState(SPLIT_SEED).permutation(len(seg))   # 무작위 순서로 번호 부여
seg["anon_id"] = [f"img_{i:05d}" for i in perm]

# ---------------- 6. 저장 (공개용 / 비공개용 분리) ----------------
os.makedirs(f"{PROJ}/configs", exist_ok=True)
os.makedirs(f"{PROJ}/private", exist_ok=True)

role_cols = [c for c in seg.columns if c.startswith("role_")]
public = seg[["anon_id", "split", "width", "height"] + role_cols].sort_values("anon_id")
public.to_csv(f"{PROJ}/configs/split_manifest.csv", index=False)      # 종양/단면/원본 파일명 없음

private = seg[["anon_id", "image_id", "split", "tumor", "plane",
               "relative_path", "mask_path"]].sort_values("anon_id")
private.to_csv(f"{PROJ}/private/mapping_private.csv", index=False)    # C, D만 사용

# ---------------- 7. 심볼릭 링크 (복사 X) ----------------
if os.path.isdir(DATA_ROOT):
    os.makedirs(f"{PROJ}/data/images", exist_ok=True)
    os.makedirs(f"{PROJ}/data/masks", exist_ok=True)
    def link(src, dst):
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    for r in private.itertuples():
        link(f"{DATA_ROOT}/{r.relative_path}", f"{PROJ}/data/images/{r.anon_id}.jpg")
        link(f"{DATA_ROOT}/{r.mask_path}", f"{PROJ}/data/masks/{r.anon_id}.png")
    print("심볼릭 링크 생성 완료")
else:
    print(f"[건너뜀] {DATA_ROOT} 없음. 이미지 압축을 푼 뒤 다시 실행하세요.")

# ---------------- 8. 검증 ----------------
print(seg.split.value_counts())
assert (seg.split == "V").sum() == 200
assert seg.anon_id.is_unique and seg.image_id.is_unique
S = {x: set(seg[seg.split == x].anon_id) for x in "VPT"}
assert not (S["V"] & S["P"]) and not (S["V"] & S["T"]) and not (S["P"] & S["T"])
for s in SEEDS:
    L = lambda p: set(seg[seg[f"role_seed{s}_p{p:02d}"] == "L"].anon_id)
    assert L(1) <= L(5) <= L(10) <= L(25)
    assert L(25) <= S["P"]
    print(f"seed{s}:", {p: len(L(p)) for p in PS})
print("검증 통과")