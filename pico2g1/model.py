"""重定向网络：残差 MLP。输入输出都做标准化（均值、标准差存在模型里）。"""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.net(x)


class Pico2G1(nn.Module):
    def __init__(self, d_in, d_out, d=512, layers=3):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_out))
        for n, v in (("x_mean", d_in), ("x_std", d_in), ("y_mean", d_out), ("y_std", d_out)):
            self.register_buffer(n, torch.ones(v) if n.endswith("std") else torch.zeros(v))

    def forward(self, x):
        h = self.inp((x - self.x_mean) / self.x_std)
        return self.out(self.blocks(h)) * self.y_std + self.y_mean


class TBlock(nn.Module):
    """时间上的残差块：沿样本序列做一维卷积。"""

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(1, c), nn.Conv1d(c, c, 3, padding=1), nn.SiLU(), nn.Conv1d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class Pico2G1Seq(nn.Module):
    """先逐样本编码、再做时间融合的版本。输入和 Pico2G1 一样是拼好的一行：K 个样本各 F 个特征，后面跟着其余输入（已定下的前帧等）。

    每个样本过同一个小编码器（F → e → c），得到 K×c；可选 n_t 个时间残差块（沿 K 个样本做一维卷积）；
    展平后和其余输入拼在一起，过宽度 d、layers 个残差块的主干。
    同样的参数量下，比“把 K 个样本直接拼起来送进全连接层”省掉了第一层的大部分参数，把它们用在深度上。
    """

    def __init__(self, d_in, d_out, d=352, layers=3, K=12, F=66, e=192, c=48, n_t=0):
        super().__init__()
        self.K, self.F = K, F
        self.enc = nn.Sequential(nn.Linear(F, e), nn.SiLU(), nn.Linear(e, c))
        self.temporal = nn.Sequential(*[TBlock(c) for _ in range(n_t)])
        self.inp = nn.Linear(K * c + (d_in - K * F), d)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_out))
        for n, v in (("x_mean", d_in), ("x_std", d_in), ("y_mean", d_out), ("y_std", d_out)):
            self.register_buffer(n, torch.ones(v) if n.endswith("std") else torch.zeros(v))

    def forward(self, x):
        x = (x - self.x_mean) / self.x_std
        B, n = len(x), self.K * self.F
        t = self.enc(x[:, :n].reshape(B, self.K, self.F))                 # (B, K, c)
        if len(self.temporal):
            t = self.temporal(t.transpose(1, 2)).transpose(1, 2)
        h = self.inp(torch.cat([t.reshape(B, -1), x[:, n:]], 1))
        return self.out(self.blocks(h)) * self.y_std + self.y_mean


def make_net(d_in, d_out, d, layers, arch=None):
    """arch 为空：原来的全连接残差网络；arch = dict(kind="seq", K, F, e, c, n_t)：逐样本编码再融合的版本。"""
    if not arch:
        return Pico2G1(d_in, d_out, d, layers)
    a = dict(arch); kind = a.pop("kind")
    assert kind == "seq", f"不认识的网络结构 {kind}"
    return Pico2G1Seq(d_in, d_out, d, layers, **a)
