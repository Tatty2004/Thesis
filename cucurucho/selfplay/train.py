"""Train a self-play model on any DealSource (DESIGN.md "Self-play").

    python -m cucurucho.selfplay.train --config cucurucho/selfplay/configs/<name>.yaml [--run NAME]
        [--device cuda|cpu] [--iters N] [--minutes M] [--out-root DIR] [--set key.sub=value ...]

Each iteration: sample `deals_per_iter` deals -> the acting profile P at every slot -> exact values
(cucurucho.profile.action_values) -> the algorithm's update. Writes to <out-root>/<run>/: config.yaml,
meta.json (git sha, device, GPU), log.csv, ckpt.pt (latest), policy/ (the exported Policy, refreshed every
`export_every` iterations and at the end), policy_t<iter>/ snapshots every `snapshot_every` iterations, and
summary.json. Sources with an exact grader (`exploitability(policy)` or `nash_conv(policy)`) are probed every
`probe_every` iterations; the probe goes to log.csv's `probe` column (exploitability for n = 2, NashConv else).

Config sections: source {kind: full|small_hu|pools3|python, n, R, split, args, target (python: "module:Class")},
algo {kind: mmd|fp|sdcfr, ...see algos.py}, net {CardSetNet kwargs}, train {iters, minutes, deals_per_iter,
minibatch, lr, amp, augment, aug_suits, aug_swap, seed, probe_every, export_every, snapshot_every},
features (null or "equity", model B)."""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path

import torch
import yaml

from cucurucho.selfplay.algos import ALGOS
from cucurucho.selfplay.layout import Layout
from cucurucho.selfplay.policy_net import NetPolicy

OUT_ROOT = Path("/n/fs/scratch/rb5709/cucurucho/runs")
ROOT = Path(__file__).resolve().parents[2]


def make_source(scfg: dict, device):
    kind = scfg.get("kind", "full")
    args = dict(scfg.get("args", {}))
    if kind == "full":
        from cucurucho.deals import FullDealSource
        return FullDealSource(scfg["n"], R=int(scfg.get("R", 64)), split=scfg.get("split", "train"), device=str(device))
    if kind == "small_hu":
        from cucurucho.exact import SmallDeckHU
        return SmallDeckHU(**args)
    if kind == "pools3":
        from cucurucho.exact import Pools3
        return Pools3(**args)
    if kind == "python":
        mod, cls = scfg["target"].split(":")
        return getattr(importlib.import_module(mod), cls)(**args)
    raise ValueError(f"unknown source kind {kind!r}")


def probe(source, policy) -> float | None:
    if hasattr(source, "exploitability") and getattr(source, "n", 2) == 2:
        return float(source.exploitability(policy))
    if hasattr(source, "nash_conv"):
        r = source.nash_conv(policy)
        return float(r[0] if isinstance(r, (tuple, list)) else r)
    return None


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "cucurucho"],
                               capture_output=True, text=True).stdout.strip()
        return sha + (" dirty" if dirty else "")
    except Exception:
        return "unknown"


def set_key(cfg: dict, dotted: str, value: str) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def feature_fn(name):
    if not name:
        return None
    if name == "equity":
        from cucurucho.features import equity_features
        return equity_features
    raise ValueError(name)


def run(cfg: dict, out: Path, device: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tc = cfg.setdefault("train", {})
    seed = int(tc.get("seed", 0))
    torch.manual_seed(seed)
    dev = torch.device(device)
    source = make_source(cfg["source"], dev)
    n = int(source.n)
    layout = Layout(n, dev)
    feats = feature_fn(cfg.get("features"))
    extra_dim = 0
    src_dev = torch.device(getattr(source, "device", "cpu") or "cpu")
    gen_src = torch.Generator(device=src_dev)
    gen_src.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 1)
    B = int(tc.get("deals_per_iter", 4096))
    if feats is not None:
        d0 = source.sample(2, gen_src)
        extra_dim = feats(d0.holes[:, 0].to(dev), d0.flops.to(dev), n, gen).shape[-1]
    algo = ALGOS[cfg["algo"]["kind"]](cfg, layout, dev, extra_dim=extra_dim, gen=gen)
    from cucurucho.profile import action_values

    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {"git": git_sha(), "device": str(dev), "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "n": n, "ctx_dim": layout.ctx_dim, "extra_dim": extra_dim}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    iters = int(tc.get("iters", 1000))
    minutes = float(tc.get("minutes", 1e9))
    probe_every = int(tc.get("probe_every", 0))
    export_every = int(tc.get("export_every", 100))
    snapshot_every = int(tc.get("snapshot_every", 0))
    cols = (["iter", "wall", "deals", "loss", "aux_loss", "mean_abs_d", "entropy", "alpha", "probe"]
            + [f"V{k}" for k in range(n)] + [f"bet{k}" for k in range(n)])
    logf = open(out / "log.csv", "w", newline="")
    log = csv.DictWriter(logf, fieldnames=cols)
    log.writeheader()

    def export(path: Path) -> NetPolicy:
        net = copy.deepcopy(algo.nets[algo.export_key()]).float()
        pol = NetPolicy(net, name=f"{out.name}", out="logit", features=cfg.get("features"),
                        meta={"run": out.name, "algo": algo.name, "n": n, "iter": t, "deals": deals_seen,
                              "git": meta["git"]}, device=dev)
        pol.save(path)
        return pol

    t0 = time.time()
    deals_seen = 0
    t = 0
    probes = []
    valid = layout.valid.float()
    for t in range(1, iters + 1):
        deals = source.sample(B, gen_src)
        holes, flops, W = deals.holes.to(dev).long(), deals.flops.to(dev).long(), deals.W.to(dev).float()
        Bt = holes.shape[0]
        cards = layout.deal_cards(holes, flops)
        extra = None
        if feats is not None:
            fl = flops[:, None].expand(Bt, n, 2, 3).reshape(Bt * n, 2, 3)
            extra = feats(holes.reshape(Bt * n, 5), fl, n, gen).to(dev).float()
        P = algo.acting_P(cards, Bt, t, extra)
        Q, reach, V = action_values(W, P)
        stats = algo.update(cards, P, Q, reach, t, extra)
        deals_seen += Bt
        row = {"iter": t, "wall": round(time.time() - t0, 2), "deals": deals_seen,
               "loss": round(stats.get("loss", float("nan")), 6),
               "aux_loss": round(stats.get("critic_loss", stats.get("regret_loss", float("nan"))), 6),
               "alpha": stats.get("alpha", "")}
        with torch.no_grad():
            w = reach * valid[None]
            d = (Q[..., 1] - Q[..., 0]) / n
            row["mean_abs_d"] = round(float((w * d.abs()).sum() / w.sum()), 5)
            p = P.clamp(1e-7, 1 - 1e-7)
            ent = -(p * p.log() + (1 - p) * (1 - p).log())
            row["entropy"] = round(float((w * ent).sum() / w.sum()), 5)
            for k in range(n):
                wk = w[:, k]
                row[f"V{k}"] = round(float(V[:, k].mean()), 5)
                row[f"bet{k}"] = round(float((wk * P[:, k]).sum() / wk.sum().clamp_min(1e-12)), 4)
        last = t == iters or (time.time() - t0) / 60 > minutes
        if probe_every and (t % probe_every == 0 or last or t == 1):
            pol = export(out / "policy")
            pv = probe(source, pol)
            if pv is not None:
                row["probe"] = round(pv, 6)
                probes.append({"iter": t, "deals": deals_seen, "wall": row["wall"], "probe": pv})
        elif export_every and (t % export_every == 0):
            export(out / "policy")
        if snapshot_every and t % snapshot_every == 0:
            export(out / f"policy_t{t:06d}")
        log.writerow(row)
        logf.flush()
        if t % max(1, int(tc.get("ckpt_every", 200))) == 0:
            torch.save({"t": t, "deals": deals_seen, "algo": algo.state_dict()}, out / "ckpt.pt")
        if t % 50 == 0 or t == 1:
            print(f"it {t} wall {row['wall']}s deals {deals_seen} loss {row['loss']} |d| {row['mean_abs_d']} "
                  f"H {row['entropy']} probe {row.get('probe', '')} bet {[row[f'bet{k}'] for k in range(n)]}",
                  flush=True)
        if last:
            break
    export(out / "policy")
    torch.save({"t": t, "deals": deals_seen, "algo": algo.state_dict()}, out / "ckpt.pt")
    logf.close()
    summary = {"run": out.name, "iters": t, "deals": deals_seen, "wall_s": round(time.time() - t0, 1),
               "probes": probes, "final_probe": probes[-1]["probe"] if probes else None, "meta": meta}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--set", nargs="*", default=[], help="overrides like algo.eta=0.5 train.lr=1e-3")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    if a.iters is not None:
        cfg.setdefault("train", {})["iters"] = a.iters
    if a.minutes is not None:
        cfg.setdefault("train", {})["minutes"] = a.minutes
    name = a.run or Path(a.config).stem
    s = run(cfg, Path(a.out_root) / name, a.device)
    print(json.dumps({k: v for k, v in s.items() if k != "probes"}, indent=1))


if __name__ == "__main__":
    main()
