"""Tiny random dataset in LeRobot v2.1 layout, only to check the code runs."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

root = Path(sys.argv[1]); key = "observation.images.ultrasound"
(root / "meta").mkdir(parents=True, exist_ok=True)
(root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
(root / f"videos/chunk-000/{key}").mkdir(parents=True, exist_ok=True)
(root / "meta/info.json").write_text(json.dumps({
    "fps": 10, "chunks_size": 1000,
    "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    "features": {key: {"dtype": "video"}, "action": {"dtype": "float32"}}}))
rng = np.random.default_rng(0)
for e in range(6):
    vw = cv2.VideoWriter(str(root / f"videos/chunk-000/{key}/episode_{e:06d}.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(30):
        vw.write(rng.integers(0, 255, (64, 64, 3), np.uint8))
    vw.release()
    a = np.zeros((30, 7), np.float32)
    a[:, :3] = rng.normal(0, 0.005, (30, 3)); a[:, 3] = 1
    pd.DataFrame({"action": list(a)}).to_parquet(root / f"data/chunk-000/episode_{e:06d}.parquet")
