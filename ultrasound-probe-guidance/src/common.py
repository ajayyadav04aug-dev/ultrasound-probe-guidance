import numpy as np
import torch
import torch.nn.functional as F


def decode(out, stats):
    """Network output -> translation (m) and unit quaternion."""
    trans = out[..., :3] * stats["std"].to(out.device) + stats["mean"].to(out.device)
    quat = F.normalize(out[..., 3:] + stats["quat"].to(out.device), dim=-1)
    return torch.cat([trans, quat], -1)


def errors(pred, true):
    """Translation error in mm, rotation error in degrees."""
    t = (pred[..., :3] - true[..., :3]).norm(dim=-1) * 1000
    dot = (F.normalize(pred[..., 3:], dim=-1) * F.normalize(true[..., 3:], dim=-1)).sum(-1).abs()
    return t, torch.rad2deg(2 * torch.acos(dot.clamp(max=1.0)))


def train_stats(episodes, ids, w):
    a = np.concatenate([episodes[i][1] for i in ids]).copy()
    a[a[:, w] < 0, 3:] *= -1
    q = a[:, 3:].mean(0)
    return {"mean": torch.tensor(a[:, :3].mean(0)), "std": torch.tensor(a[:, :3].std(0) + 1e-6),
            "quat": torch.tensor(q / np.linalg.norm(q))}


def novelty(features, bank):
    """Cosine distance to the nearest training frame: high means unfamiliar."""
    return 1 - (F.normalize(features, dim=-1) @ bank.T).max(-1).values
