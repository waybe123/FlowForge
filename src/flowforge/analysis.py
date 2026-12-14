import json
import time

import matplotlib
import psutil
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import dataset, load, loss, sample


def metrics(x: torch.Tensor, y: torch.Tensor) -> dict:
    x, y = x.flatten(1).cpu(), y.flatten(1).cpu()
    p = torch.nn.functional.normalize(
        torch.randn(x.size(1), 64, generator=torch.Generator().manual_seed(3)), dim=0
    )
    sw = ((x @ p).sort(0).values - (y @ p).sort(0).values).abs().mean()
    xx, yy, xy = torch.cdist(x, x), torch.cdist(y, y), torch.cdist(x, y)
    scale = yy.median().clamp_min(1e-6)

    def kernel(d):
        return (-0.5 * (d / scale) ** 2).exp().mean()

    radius = yy.topk(6, largest=False).values[:, -1]
    return {
        "sw1": sw.item(),
        "mmd2": float(kernel(xx) + kernel(yy) - 2 * kernel(xy)),
        "coverage": float((xy.min(0).values <= radius).float().mean()),
    }


@torch.no_grad()
def evaluate(
    model, state, solver: str = "heun", steps: int = 20, n: int = 256, seed: int = 42
) -> dict:
    device = model.freq.device
    torch.manual_seed(seed)
    x, y = dataset(state["name"], n, seed + 100, True)
    x, y = x[:n].to(device), y[:n].to(device)
    if len(x) != n or n < 6:
        raise ValueError("Need at least n rows and n >= 6")

    def draw(method, budget):
        return sample(model, n, seed, y, solver=method, steps=budget)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ref = draw("rk4", 100)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    sync()
    start = time.perf_counter()
    for _ in range(3):
        out = draw(solver, steps)
    sync()
    elapsed = (time.perf_counter() - start) / 3
    mem = psutil.Process().memory_info()
    return dict(
        name=state["name"],
        solver=solver,
        steps=steps,
        n=n,
        seed=seed,
        device=str(device),
        train_s=state["seconds"],
        velocity_mse=loss(model, x, y, state["kind"]).item(),
        integration_rmse=float((out - ref).square().mean().sqrt()),
        ms=elapsed * 1000,
        samples_s=n / elapsed,
        peak_rss_bytes=getattr(mem, "peak_wset", mem.rss),
        peak_cuda_bytes=torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else 0,
        **metrics(out, x),
    )


@torch.no_grad()
def visualize(model, state, file: str, solver="heun", steps=20, seed=42):
    image = len(model.shape) == 3
    z = sample(
        model, 16 if image else 1024, seed, trace=True, solver=solver, steps=steps
    ).cpu()
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for ax, i in zip(axes[0], [0, steps // 3, 2 * steps // 3, steps]):
        if image:
            ax.imshow(torch.cat(list(z[i, :4, 0]), 1), cmap="gray", vmin=-1, vmax=1)
        else:
            ax.scatter(*z[i, :, :2].T, s=2, color="#007f86")
            ax.set(xlim=(-3, 3), ylim=(-3, 3))
        ax.set_title(f"t = {i / steps:.2f}")
    a, b, c, d = axes[1]
    if image:
        for ax, j in zip([a, b, c], [4, 8, 12]):
            ax.imshow(
                torch.cat(list(z[-1, j : j + 4, 0]), 1), cmap="gray", vmin=-1, vmax=1
            )
            ax.axis("off")
    else:
        a.plot(*z[:, :24, :2].unbind(-1), lw=0.8)
        a.set_title("Particle paths")
        grid = torch.linspace(-2.5, 2.5, 18)
        q = torch.cartesian_prod(grid, grid)
        u = torch.zeros(len(q), model.shape[0], device=model.freq.device)
        u[:, :2] = q
        v = model(u, u.new_tensor(0.5), u.new_zeros(len(q), dtype=torch.long)).cpu()
        b.quiver(*q.T, *v[:, :2].T)
        b.set_title("Velocity at t = 0.5")
        x, _ = dataset(state["name"], 1024, 999, True)
        c.scatter(*x[:, :2].T, s=2, color="#b55520")
        c.set_title("Target")
    d.plot(state["history"], lw=0.5)
    d.set(title="Training MSE", xlabel="Update")
    fig.savefig(file, dpi=130)
    plt.close(fig)


def compare(
    file: str, device: str = "cpu", prefix: str = "results/run", full: bool = True
):
    m, s = load(file, device)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    for method in ["euler", "heun", "rk4"]:
        group = [evaluate(m, s, method, k) for k in ([5, 10, 20, 50] if full else [20])]
        rows.extend(group)
        for ax, key in zip(axes, ["integration_rmse", "sw1", "ms"]):
            ax.plot(
                [r["steps"] for r in group], [r[key] for r in group], "o-", label=method
            )
            ax.set(title=key, xlabel="Steps", yscale="log")
    axes[0].legend()
    fig.savefig(prefix + "-comparison.png")
    plt.close(fig)
    with open(prefix + ".json", "w") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    return rows
