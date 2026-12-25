"""The model that rides down through the whole guide: a small convolutional net for digits of 8 by 8 dots."""
import pathlib
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.bn(self.conv(x)))
        return self.fc(self.pool(x).flatten(1))


def digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    x = torch.tensor(d.data / 16.0, dtype=torch.float32).reshape(-1, 1, 8, 8)
    y = torch.tensor(d.target)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    x, y = x[order], y[order]
    return x[:1437], y[:1437], x[1437:], y[1437:]


def train():
    torch.manual_seed(0)
    x, y, xt, yt = digits()
    net = DigitNet()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for epoch in range(15):
        for i in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(net(x[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def load():
    """The trained net, in eval mode."""
    net = DigitNet()
    net.load_state_dict(torch.load(HERE / "digitnet.pt", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    net = train()
    torch.save(net.state_dict(), HERE / "digitnet.pt")
    x, y, xt, yt = digits()
    print("parameters", sum(p.numel() for p in net.parameters()), " test accuracy", (net(xt).argmax(1) == yt).float().mean().item())
