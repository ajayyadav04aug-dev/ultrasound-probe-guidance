"""Download and load one LeRobot v2.x folder."""
import io, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def download(repo_id, folder, out="data"):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id, repo_type="dataset", local_dir=out,
                      allow_patterns=[f"{folder}/*"])
    return Path(out) / folder


def _gray(img, size):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_episodes(root, size=224):
    """Return [(frames uint8 [T,H,W], actions float32 [T,7])]."""
    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"{info_path} not found. Check the folder path.")
    info = json.loads(info_path.read_text())
    keys = [k for k, v in info["features"].items() if v["dtype"] in ("video", "image")]
    if not keys or "action" not in info["features"]:
        raise ValueError(f"Need an image key and 'action'. Found: {list(info['features'])}")
    key = next((k for k in keys if "ultrasound" in k.lower() or "us" in k.lower().split(".")), keys[0])
    print("image key:", key, "| fps:", info.get("fps"))

    episodes = []
    for path in sorted((root / "data").rglob("episode_*.parquet")):
        idx = int(path.stem.split("_")[1])
        df = pd.read_parquet(path)
        actions = np.stack(df["action"].to_numpy()).astype(np.float32)
        if info["features"][key]["dtype"] == "video":
            video = root / info["video_path"].format(
                episode_chunk=idx // info.get("chunks_size", 1000),
                video_key=key, episode_index=idx)
            cap, frames = cv2.VideoCapture(str(video)), []
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                frames.append(_gray(img, size))
            cap.release()
        else:
            frames = [_gray(cv2.imdecode(np.frombuffer(io.BytesIO(x["bytes"]).read(), np.uint8), 0), size)
                      for x in df[key]]
        n = min(len(frames), len(actions))
        if n == 0:
            raise ValueError(f"No frames decoded for episode {idx}. Try: pip install -U opencv-python-headless")
        if abs(len(frames) - len(actions)) > 1:
            print(f"warning: episode {idx}: {len(frames)} frames vs {len(actions)} actions")
        episodes.append((np.stack(frames[:n]), actions[:n]))
    if len(episodes) < 3:
        raise ValueError("Need at least 3 episodes for train/val/test.")
    return episodes


def quat_w_index(actions):
    """Position of w: 3 if stored [w,x,y,z], 6 if [x,y,z,w]."""
    return 3 if np.abs(actions[:, 3]).mean() >= np.abs(actions[:, 6]).mean() else 6


def split(n, seed=0):
    """Split whole episodes, never single frames."""
    order = np.random.default_rng(seed).permutation(n)
    k = max(1, round(n * 0.17))
    return {"test": order[:k].tolist(), "val": order[k:2 * k].tolist(), "train": order[2 * k:].tolist()}


class Scans(Dataset):
    def __init__(self, episodes, ids, history=1, chunk=1, stride=5, augment=False):
        self.eps, self.h, self.c, self.s, self.aug = episodes, history, chunk, stride, augment
        self.index = [(e, t) for e in ids for t in range(len(episodes[e][1]))]
        self.w = quat_w_index(episodes[0][1])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, t = self.index[i]
        frames, actions = self.eps[e]
        past = [max(0, t - k * self.s) for k in range(self.h - 1, -1, -1)]
        future = [t + k * self.s for k in range(self.c)]
        mask = np.array([f < len(actions) for f in future], np.float32)
        act = actions[[min(f, len(actions) - 1) for f in future]].copy()
        act[act[:, self.w] < 0, 3:] *= -1          # q and -q are the same rotation
        x = torch.from_numpy(frames[past]).float() / 255
        if self.aug:                                # no flips or crops: they would change the action
            x = (x * (0.8 + 0.4 * torch.rand(1)) + 0.03 * torch.randn_like(x)).clamp(0, 1)
        return x, torch.from_numpy(act), torch.from_numpy(mask)
