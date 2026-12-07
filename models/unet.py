"""
models/unet.py

모든 방법(U-Net 100%, U-Net p%, self-training student, proposed student)이 공유하는 단일 구조.
Kaggle 노트북(segmentation-classification-using-resunet)의 ResUNet 본체를 따르되,
입력 채널 1, 분류 헤드 제거.

입출력 규칙
- 입력 : [B, 1, H, W], float, 0~1 (dataset.py 출력과 동일).
         H, W는 16의 배수. configs의 data.image_size(256 또는 512)와 반드시 같은 값을 쓴다.
- 출력 : [B, 1, H, W] 로짓 (sigmoid 전). 이진화는 predict_mask()로만 한다.
- 분류 헤드 없음 (M-only에서는 분류 라벨을 쓰지 않는다)
- 사전학습 가중치 없음 (MedSAM 학습 데이터와의 중복 가능성을 피함)

experiment_config.yaml 에 추가할 항목 (규칙: S0에서 고정)
    model:
      in_channels: 1
      base_channels: 32
      dropout: 0.0
    eval:
      threshold: 0.5     # 이진화 기준. predict_mask 기본값과 같아야 한다

사용 규칙
- 학습을 시작할 때마다 build_model(cfg, seed=seed)로 새로 만든다 (reinit_student: true).
  같은 seed면 U-Net p%, Self-training, Proposed의 초기 가중치가 완전히 동일하다.
"""
import torch
import torch.nn as nn

PRED_THRESHOLD = 0.5                     # 예측 이진화 기준 (평가·박스 추출 공통)
_ALLOWED_KEYS = {"in_channels", "base_channels", "dropout"}


class ResidualBlock(nn.Module):
    """conv-BN-ReLU-conv-BN + 1x1 skip -> ReLU"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        identity = self.skip(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + identity)


class UpBlock(nn.Module):
    """업샘플(ConvTranspose) -> skip과 concat -> ResidualBlock"""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.res = ResidualBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        return self.res(torch.cat([x, skip], dim=1))


class ResUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=32, dropout=0.0):
        super().__init__()
        c1, c2, c3, c4, cb = base, base * 2, base * 4, base * 8, base * 16  # 32,64,128,256,512

        self.e1 = ResidualBlock(in_channels, c1)
        self.e2 = ResidualBlock(c1, c2)
        self.e3 = ResidualBlock(c2, c3)
        self.e4 = ResidualBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(c4, cb)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.d4 = UpBlock(cb, c4, c4)
        self.d3 = UpBlock(c4, c3, c3)
        self.d2 = UpBlock(c3, c2, c2)
        self.d1 = UpBlock(c2, c1, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(
                f"입력 크기는 16의 배수여야 합니다 (받은 값: {h}x{w}). "
                "dataset.py의 image_size를 16의 배수(예: 256, 512)로 지정하세요."
            )
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))

        b = self.drop(self.bottleneck(self.pool(e4)))

        d4 = self.d4(b, e4)
        d3 = self.d3(d4, e3)
        d2 = self.d2(d3, e2)
        d1 = self.d1(d2, e1)
        return self.head(d1)  # 로짓


def build_model(cfg=None, seed=None):
    """
    cfg : model 항목 dict, 또는 model 키를 가진 experiment_config 전체 dict 둘 다 허용.
          알 수 없는 키가 있으면 에러 (오타가 조용히 기본값으로 무시되는 것을 막음).
    seed: 지정하면 이 seed로 초기 가중치를 만든다. 전역 난수 상태는 건드리지 않는다.
          같은 seed -> 같은 초기 가중치 ("동일한 Student 초기화").
    """
    cfg = dict(cfg or {})
    cfg = dict(cfg.get("model", cfg))
    unknown = set(cfg) - _ALLOWED_KEYS
    if unknown:
        raise KeyError(f"model 설정에 알 수 없는 키: {sorted(unknown)} (허용: {sorted(_ALLOWED_KEYS)})")

    def _make():
        return ResUNet(
            in_channels=cfg.get("in_channels", 1),
            out_channels=1,
            base=cfg.get("base_channels", 32),
            dropout=cfg.get("dropout", 0.0),
        )

    if seed is None:
        return _make()
    with torch.random.fork_rng(devices=[]):      # 가중치는 CPU에서 초기화됨
        torch.manual_seed(seed)
        return _make()


@torch.no_grad()
def predict_mask(model, x, threshold=PRED_THRESHOLD):
    """
    추론용. (확률, 이진 마스크)를 반환한다. 둘 다 [B, 1, H, W].
    - U-Net의 박스 추출(S4), 평가, 빈 예측 판정은 모두 이 함수의 이진 마스크를 기준으로 한다.
    - 호출 전의 train/eval 상태를 복원한다 (학습 도중 호출해도 BN 상태가 망가지지 않음).
    """
    was_training = model.training
    model.eval()
    prob = torch.sigmoid(model(x))
    model.train(was_training)
    return prob, (prob > threshold).float()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # 동작 확인 (python models/unet.py)
    m = build_model()
    n = count_parameters(m)
    print(f"파라미터 수: {n:,}  (기대값 8,115,073)")
    assert n == 8_115_073, "파라미터 수가 기대값과 다릅니다. 구조가 설계와 다른지 확인하세요."

    x = torch.randn(2, 1, 256, 256)
    y = m(x)
    assert y.shape == (2, 1, 256, 256), y.shape
    print("[OK] 출력 크기", tuple(y.shape))
    y512 = m(torch.randn(1, 1, 512, 512))
    assert y512.shape == (1, 1, 512, 512)
    print("[OK] 512 입력도 통과")

    try:
        m(torch.randn(1, 1, 225, 225))
        print("[실패] 16의 배수가 아닌 입력이 막히지 않음")
    except ValueError as e:
        print("[OK] 잘못된 크기 차단:", e)

    m.eval()
    with torch.no_grad():
        a, b = m(x), m(x)
    assert torch.equal(a, b), "eval 모드에서 결과가 달라집니다"
    print("[OK] eval 모드 결정적")

    m.train()
    t = torch.randint(0, 2, (2, 1, 256, 256)).float()
    loss = nn.functional.binary_cross_entropy_with_logits(m(x), t)
    loss.backward()
    print("[OK] backward 통과, loss =", round(loss.item(), 4))

    # ---- 추가된 검사 ----
    s1, s2, s3 = build_model(seed=3).state_dict(), build_model(seed=3).state_dict(), build_model(seed=4).state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1), "같은 seed인데 초기 가중치가 다릅니다"
    assert any(not torch.equal(s1[k], s3[k]) for k in s1 if s1[k].dtype.is_floating_point), "다른 seed인데 가중치가 같습니다"
    print("[OK] seed 초기화: 같은 seed -> 동일, 다른 seed -> 다름")

    torch.manual_seed(0); ref = torch.rand(3)
    torch.manual_seed(0); build_model(seed=5); after = torch.rand(3)
    assert torch.equal(ref, after), "build_model(seed=)가 전역 난수 상태를 바꿨습니다"
    print("[OK] 전역 난수 상태 보존")

    try:
        build_model({"base_channel": 64})            # 오타
        print("[실패] 알 수 없는 키가 막히지 않음")
    except KeyError as e:
        print("[OK] 설정 오타 차단:", e)

    n16 = count_parameters(build_model({"model": {"base_channels": 16}}))
    assert n16 == 2_031_553, n16
    print(f"[OK] experiment_config 전체 dict 입력 지원 (base 16 -> {n16:,} 파라미터)")

    m.train()
    prob, mask = predict_mask(m, x)
    assert m.training, "predict_mask가 train 상태를 복원하지 않음"
    assert prob.shape == mask.shape == (2, 1, 256, 256)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    print("[OK] predict_mask: 형태·이진값·train 상태 복원")