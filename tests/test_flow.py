import math

import pytest
import torch

from flowforge import Velocity, dataset, integrate, load, path, sample, train
from flowforge.analysis import evaluate, metrics


@pytest.mark.parametrize(
    "method,tol", [("euler", 0.15), ("heun", 0.006), ("rk4", 0.00001)]
)
def test_solver(method, tol):
    x = integrate(lambda x, t: x, torch.ones(1), 10, method)
    assert abs(x.item() - math.e) < tol
    assert abs(integrate(lambda x, t: x, x, 10, method, True).item() - 1) < tol


@pytest.mark.parametrize("kind", ["linear", "rectified", "cosine"])
def test_path(kind):
    z, x = torch.randn(2, 6, 2, dtype=torch.float64)
    t = torch.rand(6, dtype=torch.float64)
    _, v = path(z, x, t, kind)
    assert torch.allclose(
        v, (path(z, x, t + 1e-6, kind)[0] - path(z, x, t - 1e-6, kind)[0]) / 2e-6
    )


def test_training(tmp_path):
    f = tmp_path / "m.pt"
    train("moons", f, 3, conditional=True)
    train("moons", f, 2, conditional=True, resume=True)
    m, s = load(f)
    assert len(s["history"]) == 5
    assert torch.equal(sample(m, 10), sample(m, 10))
    assert evaluate(m, s, n=12)["ms"] > 0


def test_image():
    m = Velocity((1, 28, 28), 8)
    assert sample(m, 2, steps=2).shape == (2, 1, 28, 28)


@pytest.mark.parametrize("name", ["checkerboard", "moons", "swiss", "mixture"])
def test_data(name):
    x, _ = dataset(name, 16)
    assert metrics(x, x)["sw1"] == 0
    assert metrics(x, x)["coverage"] == 1
