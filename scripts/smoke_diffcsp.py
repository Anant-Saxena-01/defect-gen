"""Smoke test: does the unmodified DiffCSP run on current PyTorch here?

Builds the repo's CSPDiffusion model from its own config files, feeds it a random
toy batch of 8 clusters (about 40 atoms each), and runs a training-loss forward/backward
. Usage: python3 scripts/smoke_diffcsp.py <path to DiffCSP repo>
"""
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shims"))
sys.path.insert(0, str(repo))

import os
os.environ.setdefault("PROJECT_ROOT", str(repo))

import hydra
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

conf = repo / "conf" / "model"
cfg = OmegaConf.load(conf / "diffusion.yaml")
cfg.decoder = OmegaConf.load(conf / "decoder" / "cspnet.yaml")
cfg.beta_scheduler = OmegaConf.load(conf / "beta_scheduler" / "cosine.yaml")
cfg.sigma_scheduler = OmegaConf.load(conf / "sigma_scheduler" / "wrapped.yaml")
cfg.pop("defaults", None)
cfg.max_neighbors, cfg.radius = 20, 7.0
cfg.decoder.max_neighbors, cfg.decoder.cutoff = 20, 7.0
cfg = OmegaConf.to_container(OmegaConf.create({"model": cfg}), resolve=True)["model"]

from diffcsp.pl_modules.diffusion import CSPDiffusion

model = CSPDiffusion(**cfg, optim=None, data=None, logging=None)
print("parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")

torch.manual_seed(0)
graphs = []
for _ in range(8):
    n = int(torch.randint(30, 50, (1,)))
    graphs.append(Data(
        atom_types=torch.randint(1, 60, (n,)),
        frac_coords=torch.rand(n, 3),
        lengths=torch.tensor([[12., 12., 12.]]),
        angles=torch.tensor([[90., 90., 90.]]),
        num_atoms=torch.tensor([n]),
        num_nodes=n,
    ))
batch = Batch.from_data_list(graphs)

out = model(batch)
out["loss"].backward()
print("loss:", float(out["loss"]), "lattice:", float(out["loss_lattice"]), "coord:", float(out["loss_coord"]))
grads = [p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()]
print("all gradients finite:", all(grads))

# Sampling is not run here: the repo's sample() takes all 1000 diffusion steps, which is
# too slow on CPU. A short masked sampler is written and tested separately.
