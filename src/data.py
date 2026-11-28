import hashlib
import torch
from torch_geometric.datasets import UPFD


def load_upfd(root: str = "./data/UPFD", feature: str = "content"):
    train = UPFD(root=root, name="politifact", feature=feature, split="train")
    val = UPFD(root=root, name="politifact", feature=feature, split="val")
    test = UPFD(root=root, name="politifact", feature=feature, split="test")
    return train, val, test


def dataset_fingerprint(datasets):
    """Hash graph tensors in dataset iteration order."""
    digest = hashlib.sha256()
    for split_name, dataset in zip(("train", "validation", "test"), datasets):
        digest.update(split_name.encode("utf-8"))
        for graph in dataset:
            for key in ("x", "edge_index", "y"):
                tensor = getattr(graph, key).detach().cpu().contiguous()
                digest.update(key.encode("utf-8"))
                digest.update(str(tuple(tensor.shape)).encode("utf-8"))
                digest.update(str(tensor.dtype).encode("utf-8"))
                digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def labels_from_dataset(dataset):
    return torch.tensor([int(g.y.view(-1)[0]) for g in dataset], dtype=torch.long)