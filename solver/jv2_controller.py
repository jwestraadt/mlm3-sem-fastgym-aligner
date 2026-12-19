"""Jump, then verify, version 2: v1 (``solver.jv_controller``) plus two switchable changes.

1. **Jump guard** (``guard``). In v1 almost every ``left_area`` comes from the jump: on some volumes the pair reading
   never settles and the jump keeps walking by one or two steps per read until it leaves the area, and about half of the
   exits are the focus partner frame (taken one step *above* the candidate) at the edge. The guard is a rule about the
   controller's own behaviour; it does not know where the edge is:

   * ``max_reads``: at most this many jump reads; if the jump has not settled by then, it hands over to the
     verification (at the last candidate, or with ``handoff="sharpest"`` at the sharpest candidate it has imaged);
   * ``gate``: a jump that lands on an image more than ``gate`` (log sharpness) less sharp than the sharpest
     candidate so far ends the jump; the verification starts at that sharpest candidate;
   * ``guard_below``: the two rules above apply only when the episode's cap is at most this many images (the
     controller reads its cap, as v1's budget handling does); 0 = always;
   * ``max_jump``: a cap on each jump, lattice steps per axis (0 = none);
   * ``probe_back``: the focus partner of a candidate the jump reached by a focus move is taken one step back toward
     where it came from (explored ground) instead of one step up; with ``back_above`` only when the read limit and
     gate are not in force (cap above ``guard_below``).

2. **Network evidence in the stop decision** (``evidence``). When the sharpness rule accepts a candidate ``c`` (sharper
   than all six face neighbours, after v1's extra looks), each axis gets a posterior over the optimum's offset
   ``k in {-1, 0, +1}`` from ``c``, from two measurements and a prior:

   * sharpness: the peak of the parabola through ``c - 1, c, c + 1`` along the axis, ``d = (m- - m+) / (2 (m- + m+))``
     (``m-``, ``m+``: log-sharpness margins of ``c`` over its two neighbours), Gaussian around ``k`` with variance
     ``s0^2 + (cl / (m- + m+))^2``, so a small margin (flat or noisy peak) is weak evidence and a large one strong;
   * network: three pair reads at ``c`` along the axis, all from frames the verification has already taken:
     ``(c, c+1)``, ``(c, c-1)`` and the straddling pair ``(c-1, c+1)``. Focus: the focus-pair network (v1's) or the
     own-axis network; stigmators: the own-axis network (``train_pairnet --own``, its own-axis output only), the focus
     net's cross-axis reads from the focus pairs at ``c``, or both. ``ev_model="mean"``: the mean read, a mixture of a
     Gaussian (``sn``) and a wide outlier component (weight ``w``, width ``sw``) around ``k``. ``ev_model="geom"``:
     each pair's read modelled by where the hypothesised optimum lies relative to that pair (at frame A, at B, outside
     it, in the middle of the straddling pair), since a pair's read is reliable or not depending on that geometry
     (``GEOM``), the summed log-likelihoods weighted by ``ev_lam`` because the three reads are correlated;
   * prior ``P(k = 0) = p0``.

   The parameters are per axis type (focus, stigmator) and are fitted on training volumes; the read sources, read
   model and prior are chosen on training volumes. The final setting has this switch off (``evidence: false``). The controller moves to
   ``c + k*`` (``k*`` the per-axis maximum a posteriori) and stops there; the move costs at most the one image the
   return to ``c`` would have cost anyway, and is skipped if no image is left.

Every other step is v1's (``JVController``): the same jump, verify walk, extra looks and budget handling. With both
switches off this controller reproduces v1 exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from solver.controller import Pos, shifted
from solver.jv_controller import Episode, Finish, ImageReader, JVConfig, JVController, crop_offsets
from solver.pairnet import load_pairnet

KS = np.array([-1, 0, 1])


# ------------------------------------------------------------------------------------------------------- readers
class ImageReader2(ImageReader):
    """v1's reader plus the own-axis network (``train_pairnet --own``); only ``output[:, axis]`` is read from it."""

    def __init__(self, model_path: Path | None, own_path: Path | None, device: str | None = None):
        super().__init__(model_path, device)
        self.own = None
        if own_path is not None:
            ck_args = torch.load(own_path, map_location="cpu", weights_only=False)["args"]
            assert ck_args.get("own"), f"{own_path} is not an own-axis model"
            self.own = load_pairnet(own_path, device)
            self.own_device = next(self.own.parameters()).device

    @property
    def has_own(self) -> bool:
        return self.own is not None

    @torch.no_grad()
    def own_out(self, a_imgs: list, b_imgs: list, axis: int) -> np.ndarray:
        """Own-axis outputs ``r = (optimum - A) / (B - A)`` (n,) of pairs along ``axis``, five-crop mean."""
        a = torch.from_numpy(np.stack(a_imgs)).to(self.own_device).float()
        b = torch.from_numpy(np.stack(b_imgs)).to(self.own_device).float()
        ax = torch.full((len(a_imgs),), axis, dtype=torch.long, device=self.own_device)
        h, w, c = a.shape[1], a.shape[2], self.own.crop
        out = 0.0
        for oy, ox in crop_offsets(h, w, c):
            out = out + self.own(a[:, oy:oy + c, ox:ox + c], b[:, oy:oy + c, ox:ox + c], ax)[:, axis]
        return (out / 5).cpu().numpy()


# ------------------------------------------------------------------------------------------------------ settings
@dataclass
class JV2Config(JVConfig):
    # 1. jump guard
    guard: bool = False
    max_reads: int = 0  # jump reads before handing over to the verification (0 = no limit)
    max_jump: int = 0  # per-axis cap on one jump, lattice steps (0 = none)
    probe_back: bool = False  # focus partner toward where the candidate was reached from
    handoff: str = "last"  # after max_reads: verify from the last candidate, or the sharpest one imaged
    gate: float = -1.0  # >= 0: a jump that lands more than this (log sharpness) below the sharpest candidate so far
    # ends the jump; the verification starts at the sharpest candidate (< 0 = off)
    guard_below: int = 0  # > 0: max_reads and gate apply only when the episode's cap is at most this many images
    back_above: bool = False  # probe_back only when max_reads and gate are not in force (cap above guard_below)
    # 2. network evidence at the stop
    evidence: bool = False
    record: bool = False  # log the evidence features at every rule stop (for fitting), whether or not it acts
    stig_src: str = "own"  # own | cross | both: stigmator reads from the own-axis net, the focus net, or their mean
    focus_src: str = "focus"  # focus | own | both
    ev_p0: tuple = (0.9, 0.9)  # prior P(k = 0), per axis type (focus, stigmator)
    ev_s0: tuple = (0.3, 0.3)  # sharpness: structural spread of the parabola peak around the optimum (steps)
    ev_cl: tuple = (0.03, 0.03)  # sharpness: noise level of the margins (log units)
    ev_sn: tuple = (0.4, 0.4)  # network: core width of the read around the truth (steps)
    ev_w: tuple = (0.1, 0.1)  # network: weight of the outlier component
    ev_sw: tuple = (1.5, 1.5)  # network: width of the outlier component
    ev_bias: tuple = (0.0, 0.0)  # network: mean read error at the truth (steps, sign toward +)
    ev_model: str = "mean"  # mean: one read (mean of the three pairs); geom: each pair by its geometry under k
    ev_geom: dict | None = None  # geom: {"<t>_<class>": [bias, sn, w]}, classes A B out mid A2 B2 (see GEOM)
    ev_lam: tuple = (1.0, 1.0)  # geom: weight of the summed pair log-likelihoods (the three reads are correlated)
    # 3. verify feature: "lmin" = steer_lmin_s2 (v1, v2); otherwise a score of solver.st_score
    # ("st_ref"), used by the verify stage only (walk, extra looks, its budget fallback and the
    # evidence margins); the jump and its guard keep steer_lmin_s2
    verify_feat: str = "lmin"

    def tag(self) -> str:
        t = super().tag()
        if self.verify_feat != "lmin" and self.mode != "jump":
            t += f"_vf{self.verify_feat}"
        if self.mode != "jv":
            return t
        if self.guard:
            t += f"_g{self.max_reads}j{self.max_jump}{'b' if self.probe_back else ''}{self.handoff[0]}"
            t += f"s{self.gate:g}" if self.gate >= 0 else ""
            t += f"u{self.guard_below}" if self.guard_below > 0 else ""
            t += "a" if self.back_above else ""
        if self.evidence:
            t += f"_ev{self.stig_src}"
        return t

    @classmethod
    def from_dict(cls, d: dict) -> "JV2Config":
        d = dict(d)
        for key in ("sigma", "calib_edges", "ev_p0", "ev_s0", "ev_cl", "ev_sn", "ev_w", "ev_sw", "ev_bias", "ev_lam"):
            if key in d and d[key] is not None:
                d[key] = tuple(float(s) for s in d[key])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------------------------------- controller
class JV2Controller(JVController):
    """``controller(sim)`` for ``sem_fastgym.evaluate_controller``; see the module docstring."""

    def __init__(self, reader, cfg: JV2Config, probe: int = 1, max_sep: int = 2):
        super().__init__(reader, cfg, probe=probe, max_sep=max_sep)
        self._vf: str | None = None  # verify feature in force (None: steer_lmin_s2)

    def sharp(self, ep: Episode, p: Pos) -> float:
        """steer_lmin_s2 (v1's ``sharp``), or during the verify stage the score ``cfg.verify_feat`` when set."""
        if self._vf is None:
            return super().sharp(ep, p)
        V = ep.__dict__.setdefault("V", {})
        if p not in V:
            V[p] = self.reader.vsharp(ep.frames[p], self._vf)
        return V[p]

    # ------------------------------------------------------------------------------------------------- jump
    def jump(self, ep: Episode, steps: np.ndarray) -> tuple[Pos, np.ndarray, set]:
        cfg = self.cfg
        if not cfg.guard:
            return super().jump(ep, steps)
        pos: Pos = (0, 0, 0)
        prev: Pos | None = None
        candidates, readings = {pos}, {}
        limit = cfg.guard_below <= 0 or ep.sim.max_steps <= cfg.guard_below  # read limit and gate in force
        max_reads, gate = (cfg.max_reads, cfg.gate) if limit else (0, -1.0)
        back = cfg.probe_back and not (cfg.back_above and limit and cfg.guard_below > 0)
        while True:
            if self.left(ep) <= 0:
                raise Finish(ep.sim.rel_pos)
            if not self.partners(ep.frames, pos, 0):
                if self.left(ep) == 1:
                    if pos not in ep.frames:
                        self.acquire(ep, pos)
                    raise Finish(pos)
                side = 1
                if back and prev is not None and prev[0] != pos[0]:
                    side = -1 if prev[0] < pos[0] else 1
                self.acquire(ep, shifted(pos, 0, side * self.probe))
            if pos not in ep.frames:
                self.acquire(ep, pos)
            est = self.estimate(ep.frames, pos, steps)
            readings[pos] = est - np.array(pos, float)
            if gate >= 0 and prev is not None:  # did the jump make the image sharper?
                best = max(readings, key=lambda p: self.sharp(ep, p))
                if self.sharp(ep, pos) < self.sharp(ep, best) - gate:
                    ep.info["guard"] = 2
                    return best, readings[best], candidates
            jump = np.round(readings[pos])
            if cfg.max_jump:
                jump = np.clip(jump, -cfg.max_jump, cfg.max_jump)
            target: Pos = tuple(int(v) for v in np.array(pos) + jump)
            if target == pos:
                return pos, readings[pos], candidates
            if target in candidates:
                return target, readings[target], candidates
            if max_reads and len(readings) >= max_reads:  # not settled: hand over to the verification
                ep.info["guard"] = 1
                c = pos if cfg.handoff == "last" else max(readings, key=lambda p: self.sharp(ep, p))
                return c, readings[c], candidates
            candidates.add(target)
            prev, pos = pos, target

    # ------------------------------------------------------------------------------------------------ verify
    def verify(self, ep: Episode, c: Pos, g: np.ndarray | None, steps: np.ndarray) -> Pos:
        vf = getattr(self.cfg, "verify_feat", "lmin")
        self._vf = None if vf == "lmin" else vf
        try:
            return self._verify(ep, c, g, steps)
        finally:
            self._vf = None

    def _verify(self, ep: Episode, c: Pos, g: np.ndarray | None, steps: np.ndarray) -> Pos:
        c = super().verify(ep, c, g, steps)  # v1's walk; raises Finish when the budget ends it
        cfg = self.cfg
        if cfg.mode != "jv" or not (cfg.evidence or cfg.record):
            return c
        feats = self.features(ep, c, steps)
        if feats is None:
            return c
        k = self.decide(feats)
        if cfg.record:  # enough to replay the decision offline: where the simulator is, images used
            ep.info["ev"] = dict(c=list(c), k=[int(v) for v in k], pos=list(ep.sim.rel_pos), steps=int(ep.sim.steps),
                                 **feats)
        if not cfg.evidence or not k.any():
            return c
        t: Pos = tuple(int(v) for v in np.array(c) + k)
        if ep.sim.rel_pos != t and self.left(ep) < 1:  # no image left for the move
            return c
        ep.info["ev_move"] = [int(v) for v in k]
        return t

    def axis_reads(self, ep: Episode, c: Pos, a: int, steps: np.ndarray) -> dict:
        """Pair reads at ``c`` along axis ``a``: offsets of the optimum from ``c`` (steps), from the pairs
        ``(c, c+1)``, ``(c, c-1)`` and ``(c-1, c+1)``; per source ('focus' net, own-axis 'own' net, focus-net 'cross'
        reads of a stigmator from the focus pairs at ``c``)."""
        lo, hi = shifted(c, a, -1), shifted(c, a, 1)
        F = ep.frames
        out = {}
        geom_a = [F[c], F[c], F[lo]]
        geom_b = [F[hi], F[lo], F[hi]]

        def to_offsets(r: np.ndarray) -> list[float]:
            return [float(r[0]), float(-r[1]), float(2.0 * r[2] - 1.0)]

        if a == 0:
            out["focus"] = to_offsets(self.reader.pair_out(geom_a, geom_b)[:, 0])
        if getattr(self.reader, "has_own", False):
            out["own"] = to_offsets(np.asarray(self.reader.own_out(geom_a, geom_b, a), float))
        if a > 0:
            zlo, zhi = shifted(c, 0, -1), shifted(c, 0, 1)
            if zlo in F and zhi in F:
                raw = self.reader.pair_out([F[c], F[c]], [F[zhi], F[zlo]])
                s = np.array([1.0, -1.0])
                out["cross"] = [float(v) for v in -raw[:, a] * s * steps[0] / steps[a]]
        return out

    def features(self, ep: Episode, c: Pos, steps: np.ndarray) -> dict | None:
        """Margins and reads at a rule-accepted candidate (all six face neighbours imaged)."""
        mm, mp, reads = [], [], []
        for a in range(3):
            lo, hi = shifted(c, a, -1), shifted(c, a, 1)
            if lo not in ep.frames or hi not in ep.frames:
                return None
            Lc = self.sharp(ep, c)
            mm.append(Lc - self.sharp(ep, lo))
            mp.append(Lc - self.sharp(ep, hi))
            reads.append(self.axis_reads(ep, c, a, steps))
        return dict(mm=mm, mp=mp, reads=reads)

    def net_read(self, a: int, reads: dict) -> float | None:
        src = self.cfg.focus_src if a == 0 else self.cfg.stig_src
        if a == 0:
            names = {"focus": ["focus"], "own": ["own"], "both": ["focus", "own"]}[src]
        else:
            names = {"own": ["own"], "cross": ["cross"], "both": ["own", "cross"]}[src]
        vals = [float(np.mean(reads[n])) for n in names if n in reads]
        return float(np.mean(vals)) if vals else None

    def decide(self, feats: dict) -> np.ndarray:
        """Per-axis MAP offset of the optimum from the candidate, k in {-1, 0, 1} (see the module docstring)."""
        cfg = self.cfg
        k = np.zeros(3, int)
        for a in range(3):
            t = 0 if a == 0 else 1
            mm, mp = feats["mm"][a], feats["mp"][a]
            if mm + mp <= 0:
                continue
            if cfg.ev_model == "geom":
                src = cfg.focus_src if a == 0 else cfg.stig_src
                reads = feats["reads"][a].get(src)
                if reads is None:
                    continue
                lp = sharp_log_lik(mm, mp, t, cfg) + geom_log_lik(reads, t, cfg) + log_prior(t, cfg)
            else:
                n = self.net_read(a, feats["reads"][a])
                if n is None:
                    continue
                lp = log_posterior(mm, mp, n, t, cfg)
            k[a] = KS[int(np.argmax(lp))]
        return k


def mixture_log(e, sn: float, w: float, sw: float):
    return np.log((1 - w) * np.exp(-0.5 * (e / sn) ** 2) / sn + w * np.exp(-0.5 * (e / sw) ** 2) / sw)


def sharp_log_lik(mm: float, mp: float, t: int, cfg) -> np.ndarray:
    """log P(margins | k), k = -1, 0, 1: the parabola peak d around k, variance s0^2 + (cl / (m- + m+))^2."""
    d = (mm - mp) / (2.0 * (mm + mp))
    var_d = cfg.ev_s0[t] ** 2 + (cfg.ev_cl[t] / (mm + mp)) ** 2
    return -0.5 * (d - KS) ** 2 / var_d


def log_prior(t: int, cfg) -> np.ndarray:
    p0 = cfg.ev_p0[t]
    return np.log(np.array([(1 - p0) / 2, p0, (1 - p0) / 2]))


def log_posterior(mm: float, mp: float, n: float, t: int, cfg) -> np.ndarray:
    """log P(k | margins, read) + const for k = -1, 0, 1 (axis type ``t``: 0 focus, 1 stigmator), mean-read model."""
    r = n - cfg.ev_bias[t] - KS
    return sharp_log_lik(mm, mp, t, cfg) + mixture_log(r, cfg.ev_sn[t], cfg.ev_w[t], cfg.ev_sw[t]) + log_prior(t, cfg)


# pair p (0: (c, c+1), 1: (c, c-1), 2: (c-1, c+1)): geometry class under k = -1, 0, 1, and the pair's direction
GEOM = (({-1: "out", 0: "A", 1: "B"}, 1.0), ({-1: "B", 0: "A", 1: "out"}, -1.0), ({-1: "A2", 0: "mid", 1: "B2"}, 1.0))


def geom_log_lik(reads: list, t: int, cfg) -> np.ndarray:
    """log P(three reads | k), k = -1, 0, 1: each pair's read error (in the pair's own direction) modelled by the
    pair's geometry relative to the hypothesised optimum; the sum weighted by ``ev_lam``."""
    out = np.zeros(3)
    for p, (classes, sgn) in enumerate(GEOM):
        for j, k in enumerate(KS):
            b, sn, w = cfg.ev_geom[f"{t}_{classes[int(k)]}"]
            out[j] += mixture_log((reads[p] - k) * sgn - b, sn, w, cfg.ev_sw[t])
    return cfg.ev_lam[t] * out
