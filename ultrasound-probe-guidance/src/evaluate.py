import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .common import decode, errors, novelty
from .data import Scans, load_episodes
from .models import Policy


@torch.no_grad()
def run(model, loader, stats, dev):
    P, A, F_ = [], [], []
    for x, a, _ in loader:
        out, f = model(x.to(dev), return_features=True)
        P.append(decode(out, stats)[:, 0].cpu()); A.append(a[:, 0]); F_.append(f.cpu())
    return torch.cat(P), torch.cat(A), torch.cat(F_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, eps = {}, None
    for name in ("baseline", "temporal"):
        path = Path(args.runs) / name / "best.pt"
        if not path.exists():
            continue
        ck = torch.load(path, map_location=dev, weights_only=False)
        cfg, stats, ids = ck["cfg"], ck["stats"], ck["split"]
        eps = eps or load_episodes(args.data, cfg["image_size"])
        model = Policy(cfg["history"], cfg["chunk"], False).to(dev).eval()
        model.load_state_dict(ck["model"])
        kw = dict(history=cfg["history"], chunk=cfg["chunk"], stride=cfg["stride"])
        loader = lambda part: DataLoader(Scans(eps, ids[part], **kw), cfg["batch_size"])
        pred, true, feat = run(model, loader("test"), stats, dev)

        if not rows:
            still = torch.zeros(7); still[ck["w"]] = 1
            for label, const in (("dont_move", still), ("mean_motion", torch.cat([stats["mean"], stats["quat"]]))):
                t, r = errors(const.expand_as(true), true)
                rows[label] = {"mm": t.mean().item(), "deg": r.mean().item()}
        t, r = errors(pred, true)
        rows[name] = {"mm": t.mean().item(), "deg": r.mean().item()}

        # Stop rule: threshold from validation, effect measured on test
        _, _, bank = run(model, loader("train"), stats, dev)
        bank = torch.nn.functional.normalize(bank[::4], dim=-1)
        _, _, vf = run(model, loader("val"), stats, dev)
        thr = torch.quantile(novelty(vf, bank), 0.95).item()
        keep = novelty(feat, bank) <= thr
        rows[name]["kept_fraction"] = keep.float().mean().item()
        rows[name]["mm_when_kept"] = t[keep].mean().item() if keep.any() else None
        rows[name]["mm_when_stopped"] = t[~keep].mean().item() if (~keep).any() else None
        torch.save({"bank": bank, "threshold": thr}, path.parent / "novelty.pt")
    if not rows:
        raise SystemExit("No checkpoints found. Train first.")
    out = Path(args.results); out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    table = "| method | translation error (mm) | rotation error (deg) |\n|---|---|---|\n"
    table += "".join(f"| {k} | {v['mm']:.2f} | {v['deg']:.2f} |\n" for k, v in rows.items())
    (out / "table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
