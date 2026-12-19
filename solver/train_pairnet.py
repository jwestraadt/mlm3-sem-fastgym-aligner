"""Train PairNet on the 32 training volumes of one benchmark fold and predict on its 8 held-out volumes.

    python -m solver.data                                # once: cache the volumes as arrays
    python -m solver.train_pairnet --fold 0              # focus pairs, one benchmark fold held out
    python -m solver.train_pairnet --holdout-dates 2026-10-08   # a whole acquisition day held out
    python -m solver.train_pairnet --all-volumes --out-dir runs/final_pairnet   # the final network's recipe

Writes ``runs/pairnet/fold<k>[_axes|_own]/model.pt`` and ``heldout_pairs.npz`` (one row per held-out pair).
Offsets are in lattice steps: ``o*`` is where frame A really is relative to the optimum, ``p*`` the prediction.

``--own`` (a variant studied but not used by the final setting): pairs along all three axes, the loss only on the pair's own axis
(``r = (optimum - A) / (B - A)``), and each pair turned by one of the eight flips and rotations of the image (both
frames alike). The cross-axis outputs get no loss and are meaningless: a 90-degree turn negates both stigmator
components, but a mirror mixes them through the unknown angle between the stigmator axes and the scan, so their
targets are not known under the augmentation. Read only ``output[:, axis]`` of such a model; ``PairController``
would use the untrained cross-axis outputs and must not be given one. ``--no-axis-input`` also hides the pair axis
from the network.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from solver.data import ROOT, VolumeMeta, folds, load_volume, manifest
from solver.pairnet import PairNet

OUT = ROOT / "runs" / "pairnet"
EVAL_SEPARATIONS = (-2, -1, 1, 2)
AXIS_NAMES = ("focus", "stig X", "stig Y")


def to_device(vids: list[str], device: str) -> list[torch.Tensor]:
    return [torch.from_numpy(load_volume(v)).to(device) for v in vids]


def crop_pair(a: torch.Tensor, b: torch.Tensor, oy, ox, by, bx, crop: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop ``(B, H, W)`` uint8 stacks at per-sample offsets; B may use slightly different offsets (drift)."""
    ar = torch.arange(crop, device=a.device)
    bi = torch.arange(len(a), device=a.device)[:, None, None]
    ca = a[bi, (oy[:, None] + ar)[:, :, None], (ox[:, None] + ar)[:, None, :]]
    cb = b[bi, (by[:, None] + ar)[:, :, None], (bx[:, None] + ar)[:, None, :]]
    return ca.float(), cb.float()


def output_scales(s: torch.Tensor, axis: torch.Tensor, m: VolumeMeta) -> torch.Tensor:
    """Factors that turn the three dimensionless outputs into offsets of frame A from the optimum, in lattice steps."""
    steps = torch.tensor([m.dz, m.dsx, m.dsy], device=s.device)
    scale = s[:, None].float() * steps[axis][:, None] / steps[None, :]
    scale[torch.arange(len(s), device=s.device), axis] = -s.float()  # own axis: offset = -s * r
    return scale


def sample_batch(vols, metas: list[VolumeMeta], per_vol: int, n_vols: int, crop: int, max_sep: int, axes: bool, gen, device):
    """Random training pairs: crops A, B, the pair axis, and per-sample (true offsets of A, output scales)."""
    A, B, AX, lab = [], [], [], []
    for vi in torch.randint(len(vols), (n_vols,), generator=gen, device=device).tolist():
        vol, m = vols[vi], metas[vi]
        n, h = m.grid, m.h
        H, W = vol.shape[-2:]
        r = lambda hi: torch.randint(hi, (per_vol,), generator=gen, device=device)  # noqa: E731
        rows = torch.arange(per_vol, device=device)
        s = (r(max_sep) + 1) * (r(2) * 2 - 1)
        axis = r(3) if axes else torch.zeros(per_vol, dtype=torch.long, device=device)
        ia = torch.stack([r(n), r(n), r(n)], dim=1)  # lattice index of A: focus, stigmator X, stigmator Y
        lo, hi = (-s).clamp(min=0), n - 1 - s.clamp(min=0)
        along = lo + (torch.rand(per_vol, generator=gen, device=device) * (hi - lo + 1)).long()
        ia[rows, axis] = torch.minimum(along, hi)
        ib = ia.clone()
        ib[rows, axis] += s
        oy, ox = r(H - crop + 1), r(W - crop + 1)
        by = (oy + r(7) - 3).clamp(0, H - crop)  # up to 3 px of drift between the two frames
        bx = (ox + r(7) - 3).clamp(0, W - crop)
        a, b = crop_pair(vol[ia[:, 0], ia[:, 1], ia[:, 2]], vol[ib[:, 0], ib[:, 1], ib[:, 2]], oy, ox, by, bx, crop)
        A.append(a)
        B.append(b)
        AX.append(axis)
        lab.append(torch.cat([(ia - h).float(), output_scales(s, axis, m)], dim=1))
    A, B, AX, lab = torch.cat(A), torch.cat(B), torch.cat(AX), torch.cat(lab)
    # lower-dose frames: same noise level in both frames of a pair, independent realisations, half of the pairs
    sigma = torch.rand(len(A), 1, 1, generator=gen, device=device) * 6.0
    sigma = sigma * (torch.rand(len(A), 1, 1, generator=gen, device=device) < 0.5)
    A = A + sigma * torch.randn(A.shape, generator=gen, device=device)
    B = B + sigma * torch.randn(B.shape, generator=gen, device=device)
    return A, B, AX, lab


def d4(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """One of the eight flips and rotations per sample of a ``(B, S, S)`` stack: a turn by ``90 * (k % 4)`` degrees,
    then a left-right mirror when ``k >= 4``. Give both frames of a pair the same ``k``."""
    out = torch.empty_like(x)
    for t in range(8):
        m = k == t
        if m.any():
            y = torch.rot90(x[m], t % 4, dims=(-2, -1))
            out[m] = y.flip(-1) if t >= 4 else y
    return out


@torch.no_grad()
def predict_volume(model: PairNet, vol: torch.Tensor, m: VolumeMeta, crop: int, axes: bool, batch: int = 256,
                   tta: bool = False) -> dict:
    """Every pair (A, A + s along an axis) of one volume, s in EVAL_SEPARATIONS, averaged over five crops (and with
    ``tta`` over the eight flips and rotations too; only meaningful for the own-axis output of a ``--own`` model)."""
    n, h = m.grid, m.h
    H, W = vol.shape[-2:]
    dev = vol.device
    rows = []
    for axis in range(3 if axes else 1):
        for s in EVAL_SEPARATIONS:
            for z in range(n):
                for x in range(n):
                    for y in range(n):
                        if 0 <= (z, x, y)[axis] + s < n:
                            rows.append((axis, s, z, x, y))
    idx = torch.tensor(rows, device=dev)
    offs = [((H - crop) // 2, (W - crop) // 2), (0, 0), (0, W - crop), (H - crop, 0), (H - crop, W - crop)]
    preds = []
    for i in range(0, len(idx), batch):
        axis, s = idx[i:i + batch, 0], idx[i:i + batch, 1]
        ia = idx[i:i + batch, 2:]
        ib = ia.clone()
        ib[torch.arange(len(ia), device=dev), axis] += s
        a_full, b_full = vol[ia[:, 0], ia[:, 1], ia[:, 2]], vol[ib[:, 0], ib[:, 1], ib[:, 2]]
        out = 0.0
        for oy, ox in offs:
            oy_t, ox_t = torch.full_like(s, oy), torch.full_like(s, ox)
            a, b = crop_pair(a_full, b_full, oy_t, ox_t, oy_t, ox_t, crop)
            if tta:
                for t in range(8):
                    k = torch.full_like(s, t)
                    out = out + model(d4(a, k), d4(b, k), axis) / 8
            else:
                out = out + model(a, b, axis)
        preds.append(out / len(offs) * output_scales(s, axis, m))
    p = torch.cat(preds).cpu().numpy()
    r = idx.cpu().numpy()
    return dict(axis=r[:, 0], s=r[:, 1], oz=r[:, 2] - h, ox=r[:, 3] - h, oy=r[:, 4] - h, pz=p[:, 0], px=p[:, 1], py=p[:, 2])


def summarize(rec: dict) -> dict:
    """Held-out accuracy in lattice steps, per pair axis: the estimate along the pair's own axis, and the rest."""
    o = np.stack([rec["oz"], rec["ox"], rec["oy"]], 1).astype(float)
    err = np.abs(np.stack([rec["pz"], rec["px"], rec["py"]], 1) - o)
    out = {}
    for axis in sorted(set(rec["axis"].tolist())):
        m = rec["axis"] == axis
        own = err[m, axis]
        cross = np.delete(err[m], axis, axis=1)
        mid = o[m, axis] + rec["s"][m] / 2.0  # pair midpoint relative to the optimum, along the pair axis
        pred_mid = np.stack([rec["pz"], rec["px"], rec["py"]], 1)[m, axis] + rec["s"][m] / 2.0
        off = mid != 0
        near = np.abs(o[m]).max(1) <= 1
        out[AXIS_NAMES[axis]] = dict(
            n=int(m.sum()),
            sign=float(np.mean(np.sign(pred_mid[off]) == np.sign(mid[off]))),
            own_exact=float(np.mean(own < 0.5)), own_within1=float(np.mean(own < 1.5)),
            cross_exact=float(np.mean((cross < 0.5).all(1))), cross_within1=float(np.mean((cross < 1.5).all(1))),
            all_exact=float(np.mean((err[m] < 0.5).all(1))),
            near_own_exact=float(np.mean(own[near] < 0.5)), near_all_exact=float(np.mean((err[m][near] < 0.5).all(1))),
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--axes", action="store_true", help="also train on stigmator-X and stigmator-Y pairs")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--per-vol", type=int, default=32)
    ap.add_argument("--n-vols", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--max-sep", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--all-volumes", action="store_true", help="train on all 40 volumes (no held-out evaluation)")
    ap.add_argument("--holdout-dates", nargs="+", default=None, metavar="YYYY-MM-DD",
                    help="hold out every volume acquired on these dates (whole microscope sessions) instead of a fold")
    ap.add_argument("--eval-only", action="store_true", help="load the run's model.pt and redo the held-out prediction")
    ap.add_argument("--own", action="store_true",
                    help="pairs along all three axes, loss on the own axis only, eight flips/rotations as augmentation")
    ap.add_argument("--no-axis-input", action="store_true", help="with --own: do not tell the network the pair axis")
    ap.add_argument("--inner-holdout-dates", nargs="+", default=None, metavar="YYYY-MM-DD",
                    help="with --fold: validate on the fold's TRAINING volumes from these dates (a validation split for "
                         "design choices); the fold's held-out volumes are not used at all")
    ap.add_argument("--tta", action="store_true",
                    help="held-out prediction also averaged over the eight flips/rotations (files get a _tta suffix)")
    ap.add_argument("--out-dir", default=None,
                    help="write the run to this folder instead of runs/pairnet/<name>[_<tag>] (an existing "
                         "model.pt there is never overwritten)")
    args = ap.parse_args(argv)
    if args.own and args.axes:
        ap.error("--own and --axes are different three-axis variants; choose one")
    if args.no_axis_input and not args.own:
        ap.error("--no-axis-input needs --own")
    three = args.axes or args.own  # pairs along all three axes
    axis_input = args.axes or (args.own and not args.no_axis_input)  # the network is told the pair axis

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    metas = manifest()
    if args.all_volumes:
        train_ids, val_ids, name = sorted(metas), [], "all40"
    elif args.holdout_dates:
        val_ids = sorted(v for v, m in metas.items() if m.date in args.holdout_dates)
        train_ids = sorted(set(metas) - set(val_ids))
        name = "session" + "_".join(d.replace("-", "")[4:] for d in args.holdout_dates)
    elif args.inner_holdout_dates:
        fold = folds()[args.fold]
        val_ids = sorted(v for v in fold["train"] if metas[v].date in args.inner_holdout_dates)
        train_ids = sorted(set(fold["train"]) - set(val_ids))
        assert val_ids, "no training volume of the fold was acquired on these dates"
        name = f"fold{args.fold}_inner" + "_".join(d.replace("-", "")[4:] for d in args.inner_holdout_dates)
    else:
        fold = folds()[args.fold]
        train_ids, val_ids, name = sorted(fold["train"]), sorted(fold["val"]), f"fold{args.fold}"
    assert not set(train_ids) & set(val_ids)
    own_tag = ("own" + ("_noax" if args.no_axis_input else "")) if args.own else ""
    tag = "_".join(t for t in ("axes" if args.axes else "", own_tag, args.tag) if t)
    out_dir = Path(args.out_dir) if args.out_dir else OUT / (name + (f"_{tag}" if tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.eval_only and (out_dir / "model.pt").exists() and (args.own or args.inner_holdout_dates or args.out_dir):
        raise SystemExit(f"{out_dir / 'model.pt'} exists; use --eval-only or another --tag")

    model = PairNet(crop=args.crop, width=args.width, axes=axis_input).to(device)
    if args.eval_only:
        ck = torch.load(out_dir / "model.pt", map_location=device)
        assert ck["train_ids"] == train_ids, "the saved model was trained on other volumes"
        model.load_state_dict(ck["state_dict"])
        args.iters, train_vols, train_metas = 0, [], []
    else:
        t0 = time.time()
        train_vols = to_device(train_ids, device)
        train_metas = [metas[v] for v in train_ids]
        print(f"{out_dir.name}: {len(train_ids)} train volumes, {len(val_ids)} held out, on {device} in {time.time() - t0:.0f}s",
              flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    model.train()
    t0, run = time.time(), 0.0
    for it in range(1, args.iters + 1):
        a, b, axis, lab = sample_batch(train_vols, train_metas, args.per_vol, args.n_vols, args.crop, args.max_sep,
                                       three, gen, device)
        if args.own:
            k = torch.randint(8, (len(a),), generator=gen, device=device)
            a, b = d4(a, k), d4(b, k)
            rows = torch.arange(len(a), device=device)
            loss = F.smooth_l1_loss(model(a, b, axis)[rows, axis] * lab[rows, 3 + axis], lab[rows, axis], beta=0.5)
        else:
            loss = F.smooth_l1_loss(model(a, b, axis) * lab[:, 3:], lab[:, :3], beta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        run = loss.item() if it == 1 else 0.98 * run + 0.02 * loss.item()
        if it % 500 == 0 or it == args.iters:
            print(f"  it {it:5d}  loss {run:.4f}  {time.time() - t0:.0f}s", flush=True)
    if not args.eval_only:
        saved = vars(args) if not args.own else dict(vars(args), axes=axis_input)  # load_pairnet builds from "axes"
        torch.save({"state_dict": model.state_dict(), "args": saved, "train_ids": train_ids}, out_dir / "model.pt")
    del train_vols
    if not val_ids:
        return 0

    model.eval()
    recs, per_vol = [], {}
    for vid in val_ids:
        vol = torch.from_numpy(load_volume(vid)).to(device)
        rec = predict_volume(model, vol, metas[vid], args.crop, three, tta=args.tta) if (args.own or args.tta) else \
            predict_volume(model, vol, metas[vid], args.crop, args.axes)
        rec["vid"] = np.array([vid] * len(rec["s"]))
        per_vol[vid] = summarize(rec)
        recs.append(rec)
        del vol
    allrec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    sfx = "_tta" if args.tta else ""
    np.savez_compressed(out_dir / f"heldout_pairs{sfx}.npz", **allrec)
    summary = {"val_ids": val_ids, "overall": summarize(allrec), "per_volume": per_vol}
    if args.own:
        summary["note"] = "--own model: only own_* columns are meaningful; cross-axis outputs are untrained"
    (out_dir / f"heldout_summary{sfx}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    cols = ("sign", "own_exact", "own_within1", "cross_exact", "cross_within1", "all_exact", "near_own_exact", "near_all_exact")
    for ax_name in summary["overall"]:
        print(f"\n{ax_name + ' pairs':<14s} {'pairs':>6s} " + " ".join(f"{c:>14s}" for c in cols))
        for vid, sm in list(per_vol.items()) + [("ALL", summary["overall"])]:
            print(f"{vid:<14s} {sm[ax_name]['n']:>6d} " + " ".join(f"{sm[ax_name][c]:>14.3f}" for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
