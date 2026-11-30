from torch_geometric.utils import softmax as _softmax


def scatter_softmax(src, index, dim=-1, eps=1e-12):
    return _softmax(src, index, dim=dim)
