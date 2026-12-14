# FlowForge

Train a time-dependent transport field from Gaussian noise to numerical samples or handwritten digits. The network learns from random initialization. No pretrained generator is involved.

![Transport and field](results/moons.png)

## Environment

Local experiments used Windows 11, CPython 3.12.9, PyTorch 2.8.0+cu126, i7-12700H and RTX 3060 Laptop 6 GB. Other configurations are unverified. Use a fresh environment. See requirements-tested.txt for exact versions. Install a compatible PyTorch build first. For the measured setup use

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

```powershell
python -m pip install https://github.com/waybe123/FlowForge/releases/download/v1.0.0/flowforge-1.0.0-py3-none-any.whl
flowforge train --data moons --updates 2000 --device cuda
flowforge inspect
flowforge generate --solver heun --steps 20 --output samples
flowforge evaluate
flowforge visualize --output paths
flowforge compare --output solvers
flowforge benchmark --output budgets
```

Use --file for a checkpoint and --resume for additional updates with the same data and seed. Architecture, path, AdamW state and optional scaler are restored. Resume starts a new seeded minibatch stream. Use --profile small for batches of 32 with host data, --amp for CUDA autocasting, --conditional for dataset labels. Generation cycles through labels by default. Use --data mnist to fetch the IDX files from the OSSCI mirror. Other choices include swiss (planar Swiss roll), mixture, checkerboard and a numeric N by D .npy file. Supply normalized custom data and a separate holdout for generalization studies. CLI evaluation reuses custom rows. Field plots assume two coordinates.

## Python

```python
from flowforge import dataset, path, Velocity, train, sample, integrate, load
from flowforge.analysis import evaluate, metrics, visualize
x, classes = dataset("mixture", 512)
model, state = train("mixture", "mix.pt", width=96, depth=4, kind="rectified")
model, state = load("mix.pt")
draws = sample(model, 512, seed=12, solver="rk4", steps=10)
print(metrics(draws, x))
noise = integrate(model, draws, reverse=True)
```

For independent Gaussian z and data x, sample uniform t and minimize mean squared error against the conditional derivative. Linear CFM and first-pass rectified flow both use (1−t)z + tx with target x−z. No iterative reflow is performed. The cosine path uses cos(πt/2)z + sin(πt/2)x and its analytic derivative. Velocity uses Fourier time features, optional label embeddings and either a SiLU MLP or a convolutional encoder and decoder with a skip connection. Pass labels on the model device for conditional sampling. Use trace=True to retain every state.

## Reproduce the measurements

From this checkout run `python examples/train.py` then `python examples/report.py`. Seed 7, 2,000 AdamW updates per synthetic dataset, 3,000 mixed precision updates on MNIST. The latter took 20.78 s. Times exclude dataset loading. Sample seed 42 and the same weights across methods. Compare uses 20 steps. Benchmark sweeps 5, 10, 20 and 50. See [raw reports and plots](results) for all budgets.

| Target | Heun 20 SW1 | Batch ms |
|---|---:|---:|
| Two moons | 0.13 | 15.92 |
| Eight Gaussians | 0.28 | 27.78 |
| Swiss roll | 0.15 | 22.50 |
| MNIST | 0.14 | 73.88 |

256 samples per synthetic run and 64 test images for MNIST. SW1 averages 64 projected Wasserstein distances. MMD² uses the biased RBF estimate with median target distance bandwidth. Coverage counts targets with a sample within their fifth-neighbor radius. Integration RMSE uses 100-step RK4 as a numerical proxy. Latency averages three synchronized draws including noise creation. Peak memory covers process working set on Windows and PyTorch allocated CUDA bytes during evaluation. Single runs are noisy. Step counts cost 1, 2 or 4 field calls per step. Image distances use raw pixels and cannot establish perceptual quality. Some generated digits are broken or ambiguous.

![MNIST samples](results/mnist.png)
![Solver comparison](results/moons-comparison.png)
