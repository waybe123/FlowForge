"""Conditional flow matching with independent endpoint coupling."""

import gzip
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


def dataset(
    name: str, n: int = 8192, seed: int = 7, test: bool = False
) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    u, v = torch.rand(2, n, generator=g)
    noise = torch.randn(n, 2, generator=g)
    y = (2 * v).long()
    a = math.pi * u
    if name == "moons":
        x = (
            torch.stack(
                (
                    a.cos() * (1 - 2 * y) + y - 0.5,
                    a.sin() * (1 - 2 * y) + 0.5 * y - 0.25,
                ),
                1,
            )
            + 0.06 * noise
        )
    elif name == "mixture":
        y = (8 * v).long()
        a = y * math.pi / 4
        x = 2 * torch.stack((a.cos(), a.sin()), 1) + 0.12 * noise
    elif name == "swiss":
        a = 1.5 * math.pi * (1 + 2 * u)
        x = torch.stack((a * a.cos(), a * a.sin()), 1) / 6 + 0.03 * noise
    elif name == "checkerboard":
        r = 4 * u - 2
        x = torch.stack((r, 2 * v % 1 + 2 * y - 2 + r.floor() % 2), 1)
    elif name == "mnist":

        def read(part, offset):
            file = ("t10k" if test else "train") + "-" + part + ".gz"
            p = Path("data") / file
            p.parent.mkdir(exist_ok=True)
            if not p.exists():
                urllib.request.urlretrieve(
                    "https://ossci-datasets.s3.amazonaws.com/mnist/" + file, p
                )
            with gzip.open(p) as f:
                return torch.from_numpy(
                    np.frombuffer(f.read(), np.uint8, offset=offset).copy()
                )

        x = read("images-idx3-ubyte", 16).reshape(-1, 1, 28, 28)[:n].float() / 127.5 - 1
        y = read("labels-idx1-ubyte", 8)[:n].long()
    else:
        x = torch.tensor(np.load(name, allow_pickle=False), dtype=torch.float32)
        if x.ndim != 2:
            raise ValueError("Expected N x D")
        y = torch.zeros(len(x), dtype=torch.long)
    return x, y


def path(
    z: Tensor, x: Tensor, t: Tensor, kind: str = "linear"
) -> tuple[Tensor, Tensor]:
    t = t.reshape(-1, *([1] * (z.ndim - 1)))
    if kind in ("linear", "rectified"):
        return z.lerp(x, t), x - z
    if kind != "cosine":
        raise ValueError(kind)
    a = t * math.pi / 2
    return a.cos() * z + a.sin() * x, math.pi / 2 * (a.cos() * x - a.sin() * z)


class Velocity(nn.Module):
    def __init__(self, shape=(2,), width: int = 128, depth: int = 3, classes: int = 0):
        super().__init__()
        self.shape = tuple(shape)
        self.label = nn.Embedding(classes, 16) if classes else None
        self.register_buffer("freq", math.pi * 2 ** torch.arange(8).float())
        if len(shape) == 1:
            layers = []
            d = shape[0] + 17
            for _ in range(depth):
                layers.extend([nn.Linear(d, width), nn.SiLU()])
                d = width
            self.net = nn.Sequential(*layers, nn.Linear(d, shape[0]))
        else:
            c = shape[0]
            self.enc = nn.Sequential(nn.Conv2d(c + 17, width, 3, padding=1), nn.SiLU())
            self.mid = nn.Sequential(
                nn.Conv2d(width, width * 2, 4, 2, 1),
                nn.SiLU(),
                nn.Conv2d(width * 2, width * 2, 3, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(width * 2, width, 4, 2, 1),
                nn.SiLU(),
            )
            self.out = nn.Sequential(
                nn.Conv2d(width * 2, width, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(width, c, 3, padding=1),
            )

    def forward(self, x: Tensor, t: Tensor, y: Tensor | None = None) -> Tensor:
        t = t.reshape(-1, 1).expand(len(x), 1)
        a = t * self.freq
        e = torch.cat([a.sin(), a.cos()], 1)
        if self.label is not None:
            if y is None:
                raise ValueError("Class labels required")
            e = e + self.label(y)
        e = torch.cat([t, e], 1)
        if x.ndim == 2:
            return self.net(torch.cat([x, e], 1))
        h = self.enc(
            torch.cat([x, e[:, :, None, None].expand(-1, -1, *x.shape[2:])], 1)
        )
        return self.out(torch.cat([h, self.mid(h)], 1))


def loss(model: Velocity, x: Tensor, y: Tensor, kind: str) -> Tensor:
    t = torch.rand(len(x), device=x.device)
    state, target = path(torch.randn_like(x), x, t, kind)
    return (model(state, t, y) - target).square().mean()


def load(file: str, device: str = "cpu"):
    s = torch.load(file, weights_only=True, map_location="cpu")
    m = Velocity(**s["config"]).to(device)
    m.load_state_dict(s["weights"])
    return m, s


def train(
    name: str,
    file: str,
    updates: int = 1500,
    device: str = "cpu",
    seed: int = 7,
    kind: str = "linear",
    conditional: bool = False,
    profile: str = "standard",
    amp: bool = False,
    resume: bool = False,
    width: int | None = None,
    depth: int = 3,
):
    torch.manual_seed(seed)
    image = name == "mnist"
    x, y = dataset(name, 60000 if image else 16384, seed)
    batch = {"small": 32, "standard": 128 if image else 512}[profile]
    if resume:
        m, s = load(file, device)
        if s["name"] != name or s["seed"] != seed:
            raise ValueError("Dataset and seed must match")
    else:
        config = {
            "shape": tuple(x.shape[1:]),
            "width": width or (32 if image else 128),
            "depth": depth,
            "classes": int(y.max()) + 1 if conditional else 0,
        }
        m = Velocity(**config).to(device)
        s = {
            "config": config,
            "name": name,
            "seed": seed,
            "kind": kind,
            "history": [],
            "seconds": 0.0,
        }
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    enabled = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=enabled)
    if resume:
        opt.load_state_dict(s["optimizer"])
        if enabled and s["scaler"]:
            scaler.load_state_dict(s["scaler"])
    torch.manual_seed(seed + len(s["history"]))
    if profile == "standard":
        x, y = x.to(device), y.to(device)
    start = time.perf_counter()
    history = []
    for _ in range(updates):
        i = torch.randint(len(x), (batch,), device=x.device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=enabled):
            l = loss(m, x[i].to(device), y[i].to(device), s["kind"])
        scaler.scale(l).backward()
        scaler.step(opt)
        scaler.update()
        history.append(l.detach())
    s["history"].extend(torch.stack(history).tolist())
    s["seconds"] += time.perf_counter() - start
    s.update(
        weights=m.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict()
    )
    torch.save(s, file)
    return m, s


@torch.no_grad()
def integrate(
    f,
    x: Tensor,
    steps: int = 20,
    solver: str = "heun",
    reverse: bool = False,
    trace: bool = False,
) -> Tensor:
    if steps < 1:
        raise ValueError("Positive steps required")
    h = (-1 if reverse else 1) / steps
    states = [x]
    for i in range(steps):
        t = x.new_tensor(float(reverse) + i * h)
        a = f(x, t)
        if solver == "euler":
            x = x + h * a
        elif solver == "heun":
            x = x + h * (a + f(x + h * a, t + h)) / 2
        elif solver == "rk4":
            b = f(x + h * a / 2, t + h / 2)
            c = f(x + h * b / 2, t + h / 2)
            x = x + h * (a + 2 * b + 2 * c + f(x + h * c, t + h)) / 6
        else:
            raise ValueError(solver)
        if trace:
            states.append(x)
    return torch.stack(states) if trace else x


def sample(
    model: Velocity,
    n: int = 512,
    seed: int = 42,
    labels: Tensor | None = None,
    **options,
) -> Tensor:
    device = model.freq.device
    z = torch.randn(
        (n, *model.shape), generator=torch.Generator().manual_seed(seed)
    ).to(device)
    if labels is None and model.label is not None:
        labels = torch.arange(n, device=device) % model.label.num_embeddings
    return integrate(lambda x, t: model(x, t, labels), z, **options)
