"""python demo/app.py  (set RUN=runs/temporal to change model)"""
import os, sys
from pathlib import Path
import cv2
import gradio as gr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import decode, novelty
from src.models import Policy

run = Path(os.getenv("RUN", "runs/baseline"))
ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
cfg = ck["cfg"]
model = Policy(cfg["history"], cfg["chunk"], False).eval()
model.load_state_dict(ck["model"])
nov = torch.load(run / "novelty.pt", map_location="cpu", weights_only=False)


@torch.no_grad()
def predict(img):
    if img is None:
        return "Upload an ultrasound frame."
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (cfg["image_size"],) * 2, interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(g).float()[None, None].repeat(1, cfg["history"], 1, 1) / 255
    out, f = model(x, return_features=True)
    if novelty(f, nov["bank"]).item() > nov["threshold"]:
        return "STOP: this frame looks unlike the training data."
    a = decode(out, ck["stats"])[0, 0]
    mm = [round(v * 1000, 2) for v in a[:3].tolist()]
    return f"Move (mm, image frame): {mm}\nRotation quaternion: {[round(v, 4) for v in a[3:].tolist()]}"


gr.Interface(predict, gr.Image(type="numpy"), gr.Textbox(label="Suggested probe motion"),
             title="Ultrasound probe guidance (research demo, not for clinical use)").launch()
