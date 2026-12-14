import argparse
import json

import numpy as np
import torch

from . import load, sample, train
from .analysis import compare, evaluate, visualize


def main() -> None:
    p = argparse.ArgumentParser(description="Train and study velocity fields")
    p.add_argument(
        "command",
        choices=[
            "train",
            "generate",
            "evaluate",
            "visualize",
            "compare",
            "benchmark",
            "inspect",
        ],
    )
    p.add_argument(
        "--data",
        default="moons",
        help="moons, swiss, checkerboard, mixture, mnist or .npy",
    )
    p.add_argument("--file", default="flow.pt")
    p.add_argument("--output", default="run")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--solver", choices=["euler", "heun", "rk4"], default="heun")
    p.add_argument(
        "--path", choices=["rectified", "linear", "cosine"], default="linear"
    )
    p.add_argument("--profile", choices=["small", "standard"], default="standard")
    for k in ["amp", "conditional", "resume"]:
        p.add_argument("--" + k, action="store_true")
    for k, v in {
        "updates": 1500,
        "n": 256,
        "steps": 20,
        "seed": 7,
        "width": None,
        "depth": 3,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.command == "train":
        _, s = train(
            a.data,
            a.file,
            a.updates,
            a.device,
            a.seed,
            a.path,
            a.conditional,
            a.profile,
            a.amp,
            a.resume,
            a.width,
            a.depth,
        )
        print(s["history"][-1])
        return
    if a.command in ("compare", "benchmark"):
        print(
            json.dumps(
                compare(a.file, a.device, a.output, a.command == "benchmark"), indent=2
            )
        )
        return
    m, s = load(a.file, a.device)
    if a.command == "inspect":
        print(s["name"], s["config"], s["kind"], len(s["history"]))
    if a.command == "evaluate":
        print(json.dumps(evaluate(m, s, a.solver, a.steps, a.n, a.seed)))
    if a.command == "generate":
        np.save(
            a.output,
            sample(m, a.n, a.seed, solver=a.solver, steps=a.steps).cpu().numpy(),
        )
    if a.command == "visualize":
        visualize(m, s, a.output + ".png", a.solver, a.steps, a.seed)
