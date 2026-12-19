"""Jump, then verify: the pair network jumps close to the optimum, a fixed sharpness rule finds and confirms it.

1. **Jump.** The loop of ``solver.controller.LoopController`` with the pair network (focus pairs, probe 1): visit a
   candidate (its focus partner first, the candidate last), read where the optimum is, jump there, until the
   reading says "here" or returns to a candidate it already left.
2. **Verify and centre.** Sharpness is ``steer_lmin_s2`` (the repository's ``fft_polar_features`` channel 0,
   computed here as ``steer_lmin(image, 2.0)``, the same function) of each image the simulator returned, cached per
   position for the episode. The rule: the optimum is sharper than
   each of its six face neighbours. Starting at the jump's candidate ``c``, the controller

   * moves to the sharpest known face neighbour whenever one is sharper than ``c`` (first improvement);
   * keeps, per axis, a probability over the optimum's offset from ``c`` (``k = -K..K`` steps). The prior comes from
     the pair network's residual reading at ``c``: a calibration table ``calib`` (P(k | |reading| bin), fitted on
     training volumes) or a Gaussian of width ``sigma``; a face neighbour measured less sharp
     than ``c`` removes that side (``k`` of that sign);
   * measures next the unmeasured face neighbour most likely to be sharper (largest mass on its side);
   * stops when ``P(c is the optimum) = prod_axes P(k = 0) >= 1 - eps``. ``eps = 0`` measures all six neighbours
     (the strict rule); larger ``eps`` skips sides the prior already rules out.

   Every image taken (the jump's pair images included) is reused: a face neighbour already in the episode costs
   nothing, and when the controller moves to a neighbour it re-reads the pair network there if a focus partner is
   already recorded (``reread``). Against false local maxima, before stopping (``extra_look``): ``diag``/``diag_max``
   tie looks (a neighbour within ``diag`` of ``c`` in log sharpness: image one step beyond it; two such neighbours on
   different axes: image their diagonal) and ``check`` (image the point the pair reading at ``c`` points at). The
   search moves there if it is sharper.
3. **Budget.** With ``budget_aware`` (default) the controller reads its cap (``sim.max_steps``, public in the
   benchmark) and never takes a verification image it cannot follow with a return; when only the stop image is left
   it goes to the sharpest point seen and stops, and in the jump it takes the target without its partner. This,
   rather than ``eps``, is what lets one setting serve every budget: run at cap N it verifies as far as N allows.

Modes: ``jv`` (jump then verify), ``jump`` (the pair controller alone, ablation; reproduces
``solver.controller.PairController``), ``verify`` (sharpness walk from the start, no network, strict rule; ablation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from solver.controller import LoopController, Pos, shifted
from solver.pairnet import load_pairnet

FACE = tuple((a, e) for a in range(3) for e in (-1, 1))  # (axis, side)
K = 3  # offsets -K..K per axis in the posterior; beyond that the jump is far off and the rule walks anyway


def crop_offsets(h: int, w: int, c: int) -> tuple:
    """The five crops of ``PairController.estimate``: centre and four corners."""
    return (((h - c) // 2, (w - c) // 2), (0, 0), (0, w - c), (h - c, 0), (h - c, w - c))


# ------------------------------------------------------------------------------------------------------- readers
class ImageReader:
    """Measurements from the simulator's own frames: sharpness, and pair-network outputs averaged over five crops."""

    def __init__(self, model_path: Path | None, device: str | None = None):
        from sem_fastgym.features import steer_lmin

        self._lmin = steer_lmin
        self.model = None if model_path is None else load_pairnet(model_path, device)
        if self.model is not None:
            self.device = next(self.model.parameters()).device
            self.crop = self.model.crop

    def sharp(self, img: np.ndarray) -> float:
        """log steer_lmin_s2 of one frame (``fft_polar_features(img, DEFAULT_POLAR_CONFIG)[0]``)."""
        return math.log(self._lmin(img, 2.0))

    def vsharp(self, img: np.ndarray, name: str) -> float:
        """Log structure-tensor sharpness ``name`` of one frame (``solver.st_score``; the verify feature of
        ``JV2Config.verify_feat``)."""
        from solver.st_score import log_score

        return log_score(img, name)

    @torch.no_grad()
    def pair_out(self, a_imgs: list, b_imgs: list) -> np.ndarray:
        """Raw network outputs (n, 3) for the pairs (a_i, b_i), as ``PairController.estimate`` computes them."""
        a = torch.from_numpy(np.stack(a_imgs)).to(self.device).float()
        b = torch.from_numpy(np.stack(b_imgs)).to(self.device).float()
        axis = torch.zeros(len(a_imgs), dtype=torch.long, device=self.device)
        h, w, c = a.shape[1], a.shape[2], self.crop
        out = 0.0
        for oy, ox in crop_offsets(h, w, c):
            out = out + self.model(a[:, oy:oy + c, ox:ox + c], b[:, oy:oy + c, ox:ox + c], axis)
        return (out / 5).cpu().numpy()


# ------------------------------------------------------------------------------------------------------ settings
@dataclass
class JVConfig:
    mode: str = "jv"  # jv | jump | verify
    eps: float = 0.0  # stop when P(candidate is the optimum) >= 1 - eps; 0 = all six neighbours measured
    sigma: tuple = (0.7, 0.7, 0.65)  # width of the Gaussian prior around the pair reading (used without calib)
    calib: list | None = None  # (3, bins, 2K+1) P(offset | |reading| bin), fitted on training volumes
    calib_edges: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)  # left edges of the |reading| bins
    reread: bool = True  # after a move, re-read the pair network at the new candidate when a focus partner exists
    carry: bool = True  # after a move, keep what was measured about the other axes (separable sharpness)
    check: int = 0  # how many times per episode a stop may be challenged by the pair reading's suggested point
    diag: float = 0.0  # tie looks: a measured neighbour within diag (log sharpness) of c is a near tie ...
    diag_max: int = 0  # ... image beyond it, or the diagonal of two ties, before stopping; at most diag_max per episode
    budget_aware: bool = True  # never take an image that leaves no room to return; at the end go to the sharpest seen
    best_start: bool = False  # start the verification at the sharpest of the jump's candidates
    max_moves: int = 40  # safety limit on verification moves

    def tag(self) -> str:
        if self.mode == "jump":
            return self.mode
        if self.mode == "verify":
            return "verify" + (f"_tie{self.diag:g}x{self.diag_max}" if self.diag_max and self.diag > 0 else "")
        t = f"jv_eps{self.eps:g}"
        t += "" if self.reread else "_norr"
        t += "" if self.carry else "_nocarry"
        t += f"_chk{self.check}" if self.check else ""
        t += f"_tie{self.diag:g}x{self.diag_max}" if self.diag_max and self.diag > 0 else ""
        t += "" if self.calib is not None else "_gauss"
        t += "_best" if self.best_start else ""
        return t

    @classmethod
    def from_dict(cls, d: dict) -> "JVConfig":
        d = dict(d)
        for key in ("sigma", "calib_edges"):
            if key in d:
                d[key] = tuple(float(s) for s in d[key])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Finish(Exception):
    """The verification ran out of budget; the controller stops where it is told."""


@dataclass
class Episode:
    sim: object
    frames: dict = field(default_factory=dict)  # rel pos -> image (or table token)
    L: dict = field(default_factory=dict)  # rel pos -> log sharpness
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------- controller
class JVController(LoopController):
    """``controller(sim)`` for ``sem_fastgym.evaluate_controller``; see the module docstring."""

    def __init__(self, reader, cfg: JVConfig, probe: int = 1, max_sep: int = 2):
        super().__init__(probe=probe, max_sep=max_sep)
        self.reader, self.cfg = reader, cfg
        self.log: list[dict] = []  # one dict per episode: jump end, images used by the jump, stop reason, ...
        self._ks = np.arange(-K, K + 1)
        self._calib = self._edges = None

    # -------------------------------------------------------------------------------------------- measurements
    def sharp(self, ep: Episode, p: Pos) -> float:
        if p not in ep.L:
            ep.L[p] = self.reader.sharp(ep.frames[p])
        return ep.L[p]

    def estimate(self, frames: dict, pos: Pos, steps: np.ndarray) -> np.ndarray:
        """``PairController.estimate`` for a focus-pair network (same combination of the per-pair estimates)."""
        qs = self.partners(frames, pos, 0)
        out = self.reader.pair_out([frames[pos]] * len(qs), [frames[q] for q in qs])
        ax = np.zeros(len(qs), int)
        s = np.array([q[0] - pos[0] for q in qs], float)
        scale = s[:, None] * steps[ax][:, None] / steps[None, :]
        scale[np.arange(len(qs)), ax] = -s
        optimum = np.array(pos, float)[None, :] - out * scale
        est = np.zeros(3)
        for coord in range(3):
            own = ax == coord
            est[coord] = optimum[own, coord].mean() if own.any() else optimum[:, coord].mean()
        return est

    def residual(self, ep: Episode, pos: Pos, steps: np.ndarray) -> np.ndarray | None:
        """Pair-network estimate of the optimum minus ``pos`` (steps), if a focus partner of ``pos`` is recorded.
        Never in ``verify`` mode (no network)."""
        if self.cfg.mode != "jv" or not self.partners(ep.frames, pos, 0):
            return None
        return self.estimate(ep.frames, pos, steps) - np.array(pos, float)

    # ---------------------------------------------------------------------------------------------- episode
    def __call__(self, sim) -> None:
        if self.cfg.mode == "jump":  # the pair controller as it is (ablation)
            LoopController.__call__(self, sim)
            self.log.append(dict(mode="jump"))
            return
        m = self.metas[sim.volume_id]
        steps = np.array([m.dz, m.dsx, m.dsy])
        ep = Episode(sim=sim)
        ep.frames[(0, 0, 0)] = sim.image
        ep.info = dict(jump_end=None, jump_images=0, moves=0, checks=0, reason="")
        self.log.append(ep.info)
        try:
            if self.cfg.mode == "verify":
                c, g = (0, 0, 0), None
            else:
                c, g, cands = self.jump(ep, steps)
                ep.info["jump_end"] = c
                ep.info["jump_images"] = sim.steps
                ep.info["g"] = [round(float(v), 4) for v in g]
                if self.cfg.best_start:
                    best = max(cands, key=lambda p: self.sharp(ep, p))
                    if best != c:
                        c, g = best, self.residual(ep, best, steps)
            c = self.verify(ep, c, g, steps)
        except Finish as f:
            c = f.args[0]
            ep.info["reason"] = "budget"
        if sim.rel_pos != c and sim.steps < sim.max_steps:
            ep.frames[c] = sim.acquire(*c)
        sim.stop()

    def left(self, ep: Episode) -> int:
        return ep.sim.max_steps - ep.sim.steps if self.cfg.budget_aware else 10 ** 9

    def best_seen(self, ep: Episode) -> Pos:
        return max(ep.frames, key=lambda p: self.sharp(ep, p))

    def acquire(self, ep: Episode, p: Pos) -> None:
        ep.frames[p] = ep.sim.acquire(*p)  # raises EpisodeDone when the budget or the area is left

    def jump(self, ep: Episode, steps: np.ndarray) -> tuple[Pos, np.ndarray, set]:
        """``LoopController.__call__`` for a focus-pair network, up to the stop decision; returns the candidate, the
        residual reading there and the candidates visited. Budget-aware: with one image left the jump target is
        taken without its partner and the episode stops there."""
        pos: Pos = (0, 0, 0)
        candidates, readings = {pos}, {}
        while True:
            if self.left(ep) <= 0:
                raise Finish(ep.sim.rel_pos)
            if not self.partners(ep.frames, pos, 0):
                if self.left(ep) == 1:
                    if pos not in ep.frames:
                        self.acquire(ep, pos)
                    raise Finish(pos)
                self.acquire(ep, shifted(pos, 0, self.probe))
            if pos not in ep.frames:
                self.acquire(ep, pos)
            est = self.estimate(ep.frames, pos, steps)
            readings[pos] = est - np.array(pos, float)
            jump = np.round(readings[pos])
            target: Pos = tuple(int(v) for v in np.array(pos) + jump)
            if target == pos:
                return pos, readings[pos], candidates
            if target in candidates:
                return target, readings[target], candidates
            candidates.add(target)
            pos = target

    # ---------------------------------------------------------------------------------------------- verify
    def prior(self, g: np.ndarray | None) -> np.ndarray:
        """(3, 2K+1) probabilities over the optimum's offset from the candidate, per axis: from the calibration
        table (``cfg.calib``: per axis and |g| bin, offsets measured toward the reading's side) when given,
        else a Gaussian of width ``sigma`` around the reading."""
        if g is None:
            return np.full((3, 2 * K + 1), 1.0 / (2 * K + 1))
        if self.cfg.calib is not None:
            if self._calib is None:
                self._calib = np.asarray(self.cfg.calib, float)
                self._edges = np.asarray(self.cfg.calib_edges, float)
            out = np.empty((3, 2 * K + 1))
            for a in range(3):
                row = self._calib[a, int(np.searchsorted(self._edges, abs(g[a]), side="right")) - 1]
                out[a] = row if g[a] >= 0 else row[::-1]
            return out
        sig = np.asarray(self.cfg.sigma, float)[:, None]
        logp = -0.5 * ((self._ks[None, :] - np.asarray(g, float)[:, None]) / sig) ** 2
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def verify(self, ep: Episode, c: Pos, g: np.ndarray | None, steps: np.ndarray) -> Pos:
        """Local search on the sharpness rule from ``c`` (see the module docstring); returns where to stop."""
        cfg, ks = self.cfg, self._ks
        strict = g is None  # no network reading: only the full star stops (verify-only mode)
        base = self.prior(g)  # per-axis prior at the current candidate, before its neighbour comparisons
        carried: set = set()  # (axis, side) found less sharp at earlier candidates, for axes not moved since
        last_move, checks, diags = None, 0, 0
        while True:
            Lc = self.sharp(ep, c)
            lower, better = set(), []
            for a, e in FACE:  # free information: recorded face neighbours
                n = shifted(c, a, e)
                if n in ep.frames:
                    Ln = self.sharp(ep, n)
                    if Ln > Lc:
                        better.append((Ln, a, e))
                    else:
                        lower.add((a, e))
            post = base.copy()
            for a, e in lower | carried:
                post[a, ks * e > 0] = 0.0
            post /= post.sum(axis=1, keepdims=True)
            if better:  # move to the sharpest known neighbour
                _, a, e = max(better)
                n = shifted(c, a, e)
                new = base.copy()
                row = np.zeros_like(post[a])  # along a the optimum is on side e of c: offset k - e from n
                for i, k in enumerate(ks):
                    if k * e > 0:
                        row[i - e] += post[a, i]
                new[a] = row / row.sum() if row.sum() > 0 else np.eye(len(ks))[K]
                fresh = self.residual(ep, n, steps) if cfg.reread else None
                base = self.prior(fresh) if fresh is not None else new
                carried = {(b, s) for b, s in lower | carried if b != a} if cfg.carry else set()
                c, last_move = n, (a, e)
                ep.info["moves"] += 1
                if ep.info["moves"] > cfg.max_moves:
                    raise Finish(self.best_seen(ep))
                continue
            open_sides = [(a, e) for a, e in FACE if shifted(c, a, e) not in ep.frames]
            p_here = float(np.prod(post[:, K]))
            if not open_sides or (not strict and p_here >= 1.0 - cfg.eps):
                t, kind = self.extra_look(ep, c, Lc, lower, steps, diags < cfg.diag_max, checks < cfg.check)
                if t is not None:  # one more image against a false local maximum
                    diags += kind == "tie"
                    checks += kind == "net"
                    ep.info[kind] = ep.info.get(kind, 0) + 1
                    self.acquire(ep, t)
                    if self.sharp(ep, t) > Lc:  # start over around t
                        moved = [i for i in range(3) if t[i] != c[i]]
                        fresh = self.residual(ep, t, steps) if cfg.reread else None
                        if fresh is not None:
                            base = self.prior(fresh)
                        else:
                            base, p0 = post.copy(), self.prior(None if strict else np.zeros(3))
                            base[moved] = p0[moved]
                        carried = {(b, s) for b, s in lower | carried if b not in moved} if cfg.carry else set()
                        c, last_move = t, None
                        ep.info["moves"] += 1
                    continue
                ep.info["reason"] = "rule"
                return c
            # next measurement: the side most likely to hold the optimum (ties: the last move's direction)
            a, e = max(open_sides, key=lambda s: (float(post[s[0], ks * s[1] > 0].sum()), s == last_move))
            if self.left(ep) < 2:  # no room for the neighbour and a return: stop at the sharpest point seen
                raise Finish(self.best_seen(ep))
            self.acquire(ep, shifted(c, a, e))

    def extra_look(self, ep: Episode, c: Pos, Lc: float, lower: set, steps: np.ndarray, tie_ok: bool,
                   net_ok: bool) -> tuple[Pos | None, str]:
        """Before stopping at ``c``: a point worth one more image, or None.

        ``tie`` (margin ``cfg.diag``): a measured neighbour nearly as sharp as ``c`` may hide a flat ridge, so look
        one step beyond it (two steps from ``c`` along that axis); two nearly tied neighbours on different axes may
        hide a diagonal ridge, so look at their common diagonal. The smallest margin goes first.
        ``net``: the pair reading at ``c`` (if a focus partner is recorded) points at another point within one step
        on every axis."""
        if self.left(ep) < 2:
            return None, ""
        if tie_ok and self.cfg.diag > 0:
            near = sorted((Lc - self.sharp(ep, shifted(c, a, e)), a, e) for a, e in lower)
            near = [x for x in near if x[0] < self.cfg.diag]
            looks = [(m, shifted(shifted(c, a, e), a, e)) for m, a, e in near]
            looks += [(max(m1, m2), shifted(shifted(c, a1, e1), a2, e2))
                      for i, (m1, a1, e1) in enumerate(near) for m2, a2, e2 in near[i + 1:] if a1 != a2]
            looks = [x for x in sorted(looks) if x[1] not in ep.frames]
            if looks:
                return looks[0][1], "tie"
        if net_ok:
            r = self.residual(ep, c, steps)
            if r is not None:
                t: Pos = tuple(int(v) for v in np.array(c) + np.round(r))
                if t != c and max(abs(t[i] - c[i]) for i in range(3)) <= 1 and t not in ep.frames:
                    return t, "net"
        return None, ""
