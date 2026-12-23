"""내가 직접 만드는 신경망.

약속은 하나뿐이다. forward(x, t, m)이 x와 같은 모양의 텐서를 돌려준다.
  x: (배치, 1, 64, 64)  노이즈가 섞인 그림
  t: (배치,)            시점. 0(거의 원본) ~ 999(거의 노이즈)
  m: (배치,)            재질 번호. 0 천, 1 나무, 2 가죽, 3 돌
  돌려줄 것: (배치, 1, 64, 64)  x에 섞여 있다고 생각하는 노이즈

모양 검사:   python mynet.py
학습:        python train_tiny.py 500 ../../results/mynet/step1.npz mynet:MyNet
그림 보기:   python show.py ../../results/mynet/step1.npz
"""

import torch
import torch.nn as nn
import tiny
import torch.nn.functional as F


class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: 여기에 층을 만든다
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.act = nn.SiLU()
        self.down = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(64, 64, 3, padding=1)
        self.up2 = nn.Conv2d(128, 64, 3, padding=1)
        self.up = nn.Conv2d(96, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 1, 3, padding=1)
        self.mat = nn.Embedding(4, 32)
        self.time = nn.Linear(32, 32)

    def forward(self, x, t, m):
        # TODO: x와 같은 모양의 텐서를 돌려준다
        te = self.time(tiny.time_embedding(t, 32))[..., None, None]
        e = self.mat(m)[..., None, None]
        h1 = self.act(self.conv1(x) + e + te)
        h2 = self.act(self.down(h1))
        h = self.act(self.down2(h2))
        h = self.act(self.mid(h))
        h = F.interpolate(h, scale_factor=2)
        h = torch.cat([h, h2], dim=1)
        h = self.act(self.up2(h))
        h = F.interpolate(h, scale_factor=2)
        h = torch.cat([h, h1], dim=1)
        h = self.act(self.up(h))
        return self.conv3(h)


if __name__ == "__main__":
    net = MyNet()
    x, t, m = torch.randn(8, 1, 64, 64), torch.randint(0, 1000, (8,)), torch.randint(0, 4, (8,))
    out = net(x, t, m)
    assert out.shape == x.shape, f"출력 모양이 {tuple(out.shape)}이다. {tuple(x.shape)}이어야 한다"
    print("모양 통과. 파라미터", sum(p.numel() for p in net.parameters()), "개")
