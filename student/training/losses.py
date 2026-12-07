"""
student/training/losses.py

손실: BCE + Dice (기본 가중치 1 : 1). 모델은 로짓을 내므로 여기서 sigmoid를 적용한다.
- 입력 logits  : [B, 1, H, W] (sigmoid 적용 전)
- 입력 targets : [B, 1, H, W] float, 값은 0 또는 1 (dataset.py 출력)

Dice는 "이미지별"로 계산한 뒤 평균한다 (배치 전체 픽셀을 합쳐 계산하지 않음).
이유: 평가 지표(이미지별 Dice)와 같은 방식으로 맞추고, 큰 종양이 작은 종양을 가리지 않게 하려는 것.

sample_weight (선택): 이미지별 가중치 [B]. 기본은 None(모든 이미지 동일).
실행계획서의 신뢰도 필터(S7)는 pseudo-mask를 "선택/제거"하는 방식이라 가중치를 쓰지 않는다.
신뢰도 soft 가중치는 계획서에 없는 추가 실험이므로, 쓰게 되면 별도 실험으로 기록할 것.

dice_score_per_image는 학습 중 모니터링용이다.
- threshold는 호출하는 쪽(train.py)이 experiment_config.yaml의 eval.threshold를 넘긴다.
- 최종 평가(Dice, IoU, HD95)와 빈 예측의 처리 규칙은 D의 evaluate 코드가 정한 것을 따른다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_mean(per_sample, sample_weight=None):
    if sample_weight is None:
        return per_sample.mean()
    w = sample_weight.to(device=per_sample.device, dtype=per_sample.dtype)
    return (per_sample * w).sum() / w.sum().clamp_min(1e-8)


def bce_loss(logits, targets, sample_weight=None):
    logits, targets = logits.float(), targets.float()      # AMP(fp16) 사용 시에도 안전하게
    per_pixel = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return _weighted_mean(per_pixel.mean(dim=(1, 2, 3)), sample_weight)


def dice_loss(logits, targets, smooth=1.0, sample_weight=None):
    logits, targets = logits.float(), targets.float()      # 픽셀 합이 fp16 범위를 넘을 수 있음(512x512=262k)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return _weighted_mean(1.0 - dice, sample_weight)


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, targets, sample_weight=None):
        b = bce_loss(logits, targets, sample_weight)
        d = dice_loss(logits, targets, self.smooth, sample_weight)
        return self.bce_weight * b + self.dice_weight * d


@torch.no_grad()
def dice_score_per_image(logits, targets, threshold=0.5, eps=1e-6):
    """이미지별 Dice, 반환 [B]. 모니터링용 (빈 예측 처리는 최종 평가 규칙과 별개)."""
    preds = (torch.sigmoid(logits.float()) > threshold).float()
    targets = targets.float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    denom = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (2.0 * inter + eps) / (denom + eps)


if __name__ == "__main__":
    # 동작 확인 (python training/losses.py)
    torch.manual_seed(0)
    B, H, W = 4, 64, 64
    t = (torch.rand(B, 1, H, W) > 0.9).float()
    t[0] = 0.0
    t[0, :, 10:20, 10:20] = 1.0                       # 첫 이미지는 확실히 종양이 있게
    crit = BCEDiceLoss()

    perfect = (t * 2 - 1) * 20.0                      # 정답과 일치하는 확신 있는 로짓
    wrong = -perfect
    rand = torch.randn(B, 1, H, W)
    lp, lw, lr_ = crit(perfect, t).item(), crit(wrong, t).item(), crit(rand, t).item()
    assert lp < 0.01, lp
    assert lp < lr_ < lw, (lp, lr_, lw)
    print(f"[OK] 손실 크기 순서: 완벽 {lp:.4f} < 랜덤 {lr_:.4f} < 반대 {lw:.4f}")

    d = dice_score_per_image(perfect, t)
    assert d.shape == (B,) and torch.all(d > 0.999), d
    print("[OK] 완벽한 예측의 이미지별 Dice = 1")

    # 겹침이 절반인 경우: Dice = 2*2 / (4+4) = 0.5
    tt = torch.zeros(1, 1, 4, 4); tt[0, 0, 0, :] = 1.0
    lg = torch.full((1, 1, 4, 4), -20.0); lg[0, 0, 0, :2] = 20.0; lg[0, 0, 1, :2] = 20.0
    assert abs(dice_score_per_image(lg, tt).item() - 0.5) < 1e-4
    print("[OK] 손으로 계산한 Dice(0.5)와 일치")

    empty = torch.full((1, 1, 4, 4), -20.0)
    assert dice_score_per_image(empty, tt).item() < 1e-4
    print("[OK] 종양이 있는데 빈 예측이면 Dice ~ 0")

    w_uniform = torch.ones(B)
    assert torch.allclose(crit(rand, t), crit(rand, t, w_uniform), atol=1e-6)
    w_first = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.allclose(crit(rand, t, w_first), crit(rand[:1], t[:1]), atol=1e-6)
    print("[OK] sample_weight: 균등이면 평균과 같고, 한 장만 1이면 그 이미지 손실과 같음")

    x = rand.clone().requires_grad_(True)
    crit(x, t).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print("[OK] backward 통과, 기울기 유한")