# -*- coding: utf-8 -*-
# 우리 프로젝트에서 MedSAM을 쓰는 창구.
#
# 출처: bowang-lab/MedSAM, commit d71e8a1a99ad751840a22a7fa3ecfb4166fb1488
#       MedSAM_Inference.py
# 가져온 부분:
#   - 사진 준비: 흑백 -> 3채널, 1024 크기 변경, min-max 정규화 (원본 114~130줄)
#   - 박스를 1024 기준으로 바꾸기 (원본 134줄)
#   - 사진 특징 계산 image_encoder (원본 136줄)
#   - medsam_inference 함수: 박스 -> 마스크, sigmoid, 원래 크기로 되돌림, 0.5 기준 (원본 44~72줄)
# 뺀 부분: 명령줄 입력, 그림 그리기, 파일 저장 (원본 22~41, 75~107, 139~154줄)
# 바꾼 부분:
#   - 1024 크기 변경을 skimage.transform.resize 대신 같은 계산을 하는 scipy.ndimage.zoom으로 함
#     (resize_like_skimage 함수 설명 참고). 연구실 PC와 팀 서버에 scikit-image가 없어서.
#   - 한 장을 처리하는 스크립트를 함수 3개(load_medsam, encode_image, predict_mask)로 나눔.
#     사진 특징은 한 번만 계산하고 박스만 바꿔 여러 번 쓸 수 있게 하려는 것.

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

from .build import build_medsam_vit_b

WEIGHTS_PATH = "/nfs/team/weights/medsam_vit_b.pth"
MEDSAM_SIZE = 1024   # MedSAM 입력 크기 (원본 121줄)
THRESHOLD = 0.5      # 0/1로 나누는 기준값 (원본 71줄)


def load_medsam(checkpoint=WEIGHTS_PATH, device="cuda"):
    """모델을 만들고 가중치를 넣어 device에 올린다 (원본 110~112줄)."""
    model = build_medsam_vit_b(checkpoint=checkpoint)
    model = model.to(device)
    model.eval()
    return model


def to_uint8(image):
    """0~1 소수(팀 SegDataset 출력) 또는 0~255 정수 사진을 0~255 uint8 (H, W)로 바꾼다.

    공식 코드는 사진 파일을 0~255 정수로 읽어서 시작하므로 같은 형태로 맞춘다.
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image).squeeze()
    if image.dtype == np.uint8:
        return image
    if image.max() <= 1.0:
        image = image * 255.0
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def resize_like_skimage(img, out_hw):
    """skimage.transform.resize(img, out_hw, order=3, preserve_range=True,
    anti_aliasing=True)와 같은 계산을 scipy로 한다.

    scikit-image 0.26의 resize 내부 동작:
      - 키울 때는 anti_aliasing의 흐림 정도(sigma)가 0이라 흐림 처리가 없음
      - ndi.zoom(order=3, mode="mirror", grid_mode=True)로 크기 변경
        ("mirror"는 skimage의 기본 mode="reflect"에 해당)
      - 결과를 입력 사진의 최솟값~최댓값 범위로 자름 (clip=True)
    주의: 이 함수는 사진을 키우는 경우(512 -> 1024)만 확인했다.
    """
    img = img.astype(np.float64)
    zoom = [out_hw[0] / img.shape[0], out_hw[1] / img.shape[1]] + [1] * (img.ndim - 2)
    out = ndi.zoom(img, zoom, order=3, mode="mirror", grid_mode=True)
    return np.clip(out, img.min(), img.max())


def preprocess_image(image):
    """사진 -> MedSAM 입력 (1, 3, 1024, 1024) float 텐서 (원본 114~130줄)."""
    img_np = to_uint8(image)
    if img_np.ndim == 2:
        img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
    else:
        img_3c = img_np
    img_1024 = resize_like_skimage(img_3c, (MEDSAM_SIZE, MEDSAM_SIZE)).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip(
        img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
    )  # 0~1로 맞춤 (min-max 정규화)
    return torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def encode_image(model, image):
    """사진 특징을 계산한다. 사진 한 장당 한 번만 하면 된다.

    image: (H, W) 흑백 사진. 0~1 소수 또는 0~255 정수.
    반환: (특징 (1, 256, 64, 64), (H, W))
    """
    img_np = to_uint8(image)
    H, W = img_np.shape[:2]
    x = preprocess_image(img_np).to(next(model.parameters()).device)
    return model.image_encoder(x), (H, W)


@torch.no_grad()
def predict_mask(model, embedding, box, image_hw, threshold=THRESHOLD):
    """박스 하나로 마스크를 만든다 (원본 134줄 + medsam_inference 44~72줄).

    box: [x1, y1, x2, y2], 사진(H, W) 픽셀 좌표 기준 (팀 설정 box_coord_space: image_size)
    반환: (H, W) uint8 0/1 마스크
    """
    H, W = image_hw
    box_np = np.asarray(box, dtype=np.float64).reshape(1, 4)
    box_1024 = box_np / np.array([W, H, W, H]) * MEDSAM_SIZE

    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=embedding.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = model.mask_decoder(
        image_embeddings=embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    low_res_pred = torch.sigmoid(low_res_logits)
    low_res_pred = F.interpolate(low_res_pred, size=(H, W), mode="bilinear", align_corners=False)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()
    return (low_res_pred > threshold).astype(np.uint8)
