"""Pure-PyTorch stand-in for the few torch_scatter functions DiffCSP uses.

torch_scatter has no prebuilt wheel for current PyTorch here, so these call
torch_geometric.utils.scatter, which computes the same reductions.
"""
import torch
from torch_geometric.utils import scatter as _pyg_scatter
from . import composite  # noqa: F401


def scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    if reduce == "add":
        reduce = "sum"
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


def segment_coo(src, index, out=None, dim_size=None, reduce="sum"):
    return scatter(src, index, dim=0, dim_size=dim_size, reduce=reduce)


def segment_csr(src, indptr, out=None, reduce="sum"):
    counts = indptr[1:] - indptr[:-1]
    index = torch.repeat_interleave(torch.arange(len(counts), device=src.device), counts)
    return scatter(src, index, dim=0, dim_size=len(counts), reduce=reduce)
