import torch

from flowforge import load
from flowforge.analysis import compare, visualize

torch.set_num_threads(2)
for name in ["moons", "mixture", "swiss", "mnist"]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, s = load(name + ".pt", device)
    visualize(m, s, "results/" + name + ".png")
    if name != "mnist":
        compare(name + ".pt", device, "results/" + name)
    else:
        import json

        from flowforge.analysis import evaluate

        with open("results/mnist.json", "w") as f:
            json.dump([evaluate(m, s, n=64)], f, indent=2, allow_nan=False)
