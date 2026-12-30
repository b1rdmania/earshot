"""Fit one shared scoring function to within-utterance rating differences."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.v2.data import check_split, training_groups


def train(root, task="urgent"):
    if task == "somos":
        source = json.loads((root / "train.json").read_text())
        test = json.loads((root / "test.json").read_text())
        check_split(source, test)
    elif task == "urgent":
        source = training_groups(root)
    else:
        raise ValueError(task)
    fit(root, source, task, root / "earshot2.npz")


def fit(root, source, task, output):
    from earshot.dcn import require_offline

    require_offline()
    import torch
    from torch import nn

    torch.manual_seed(211)
    torch.set_num_threads(3)
    groups = defaultdict(list)
    for group in source:
        groups[len(group)].append(group)
    arrays = []
    for size, items in groups.items():
        print(size, len(items), flush=True)
        x = np.stack(
            [
                np.stack(
                    [
                        np.load(
                            root / "features" / (r["ids"][0] + ".npy"),
                            allow_pickle=False,
                        )
                        for r in g
                    ]
                )
                for g in items
            ]
        )
        y = np.array([[r["score"] for r in g] for g in items], dtype="f")
        arrays.append((x, y))
    all_x = np.concatenate([x.reshape(-1, x.shape[-1]) for x, y in arrays])
    center = all_x.mean(0, dtype=float).astype("f")
    scale = all_x.std(0, dtype=float).clip(min=1e-5).astype("f")
    batches = [
        (
            torch.from_numpy(((x - center) / scale).clip(-5, 5)),
            torch.from_numpy(y - y.mean(1, keepdims=True)),
        )
        for x, y in arrays
    ]
    model = nn.Sequential(
        nn.Linear(len(center), 96),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Linear(32, 1, bias=False),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for epoch in range(20):
        schedule = []
        for x, y in batches:
            for ids in torch.randperm(len(x)).split(16):
                schedule.append((x, y, ids))
        for i in torch.randperm(len(schedule)):
            x, y, ids = schedule[i]
            raw = model(x[ids]).squeeze(-1)
            # Centered squared error equals the mean squared pair-difference error up to a constant.
            loss = ((raw - raw.mean(1, keepdim=True) - y[ids]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch == 15:
            opt.param_groups[0]["lr"] = 0.0003
    from earshot.earshot2 import predict

    weights = {"center": center, "scale": scale}
    for name, layer in zip("abc", [model[0], model[3], model[5]], strict=True):
        weights[name] = layer.weight.detach().numpy().T
        if layer.bias is not None:
            weights[name + "_bias"] = layer.bias.detach().numpy()
    model.eval()
    with torch.no_grad():
        ref = model(batches[0][0][0]).flatten().numpy()
    np.testing.assert_allclose(ref, predict(weights, arrays[0][0][0]), atol=2e-5)
    np.savez(output, task=task, **weights)


if __name__ == "__main__":
    train(Path(sys.argv[1]), *sys.argv[2:])
