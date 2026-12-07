# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in this directory (Apache License 2.0).
#
# 출처: bowang-lab/MedSAM, commit d71e8a1a99ad751840a22a7fa3ecfb4166fb1488
#       segment_anything/build_sam.py
# 가져온 부분:
#   - build_sam_vit_b 의 vit_b 설정값 (원본 44~51줄)
#   - _build_sam 의 모델 조립 (원본 62~108줄)
#   - 가중치 불러오기 (원본 142~145줄)
# 뺀 부분: vit_h / vit_l 모델, 원래 SAM 가중치 자동 다운로드 (원본 21~41, 110~140줄)
# 바꾼 부분: checkpoint=None 이면 가중치를 넣지 않고 그대로 돌려줌
#            (원본은 None일 때 Path(None)에서 오류가 남)

from functools import partial

import torch

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer


def build_medsam_vit_b(checkpoint=None):
    """MedSAM(ViT-B) 모델을 만들고, checkpoint가 있으면 가중치를 넣어 돌려준다."""
    # vit_b 설정값 (원본 build_sam_vit_b)
    encoder_embed_dim = 768
    encoder_depth = 12
    encoder_num_heads = 12
    encoder_global_attn_indexes = [2, 5, 8, 11]

    # 모델 조립 (원본 _build_sam)
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    sam.eval()

    # 가중치 불러오기 (원본 142~145줄)
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f, map_location=torch.device("cpu"))
        sam.load_state_dict(state_dict)
    return sam
