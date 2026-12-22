import argparse, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from .common import decode, errors, train_stats
from .data import Scans, load_episodes, split, quat_w_index
from .models import Policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", choices=["baseline", "temporal"], default="baseline")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="runs")
    p.add_argument("--epochs", type=int)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["epochs"] = args.epochs or cfg["epochs"]
    if args.model == "baseline":
        cfg["history"] = cfg["chunk"] = 1
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    eps = load_episodes(args.data, cfg["image_size"])
    ids = split(len(eps), cfg["seed"])
    w = quat_w_index(eps[0][1])
    stats = train_stats(eps, ids["train"], w)
    kw = dict(history=cfg["history"], chunk=cfg["chunk"], stride=cfg["stride"])
    train = DataLoader(Scans(eps, ids["train"], augment=True, **kw), cfg["batch_size"], shuffle=True, num_workers=cfg.get("workers", 2))
    val = DataLoader(Scans(eps, ids["val"], **kw), cfg["batch_size"], num_workers=cfg.get("workers", 2))

    model = Policy(cfg["history"], cfg["chunk"], not args.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    start, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print("resuming at epoch", start)

    for epoch in range(start, cfg["epochs"]):
        model.train(); total = 0.0
        for x, a, m in train:
            x, a, m = x.to(dev), a.to(dev), m.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                raw = model(x)
            pred = decode(raw.float(), stats)
            std = stats["std"].to(dev)
            lt = F.smooth_l1_loss(pred[..., :3] / std, a[..., :3] / std, reduction="none").mean(-1)
            lr_ = 1 - (pred[..., 3:] * F.normalize(a[..., 3:], dim=-1)).sum(-1).abs()
            loss = ((lt + 10 * lr_) * m).sum() / m.sum()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item()
        sched.step()

        model.eval(); te, re = [], []
        with torch.no_grad():
            for x, a, _ in val:
                t, r = errors(decode(model(x.to(dev)), stats)[:, 0], a[:, 0].to(dev))
                te.append(t); re.append(r)
        te, re = torch.cat(te).mean().item(), torch.cat(re).mean().item()
        print(f"epoch {epoch}  loss {total / len(train):.3f}  val {te:.2f} mm  {re:.2f} deg")
        score = te + re
        ck = {"model": model.state_dict(), "cfg": cfg, "stats": stats, "split": ids, "w": w,
              "epoch": epoch, "best": min(best, score)}
        if score < best:
            best = score
            torch.save(ck, out / "best.pt")
        torch.save({**ck, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, out / "last.pt")


if __name__ == "__main__":
    main()
