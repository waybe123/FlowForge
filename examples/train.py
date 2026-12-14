import torch

from flowforge import train

torch.set_num_threads(2)
for name in ["moons", "mixture", "swiss", "mnist"]:
    m, s = train(
        name,
        name + ".pt",
        3000 if name == "mnist" else 2000,
        device="cuda" if torch.cuda.is_available() else "cpu",
        amp=name == "mnist",
        kind="rectified" if name == "mixture" else "linear",
    )
    print(name, s["seconds"], sum(s["history"][-100:]) / 100, flush=True)
