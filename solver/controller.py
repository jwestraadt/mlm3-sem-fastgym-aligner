"""The basic closed loop driven by a pair estimator, on the SEM-FASTGym simulator.

Each iteration turns pairs of frames one lattice step apart along focus into an estimate of where the optimum is,
jumps there, and stops once the pair taken at the candidate says the candidate is the optimum. This is the "jump
only" controller; ``solver.jv_controller`` and ``solver.jv2_controller`` build the verify stage and the guard on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from solver.data import manifest
from solver.pairnet import load_pairnet

Pos = tuple[int, int, int]


def shifted(p: Pos, axis: int, by: int) -> Pos:
    q = list(p)
    q[axis] += by
    return tuple(q)


class LoopController:
    """``controller(sim)`` for ``sem_fastgym.evaluate_controller``. Positions are episode-relative lattice steps.
    Subclasses give ``estimate``; ``axes`` says whether the estimator also reads stigmator pairs."""

    axes = False

    def __init__(self, probe: int = 1, max_sep: int = 2, max_move: float | None = None):
        self.probe, self.max_sep, self.max_move = probe, max_sep, max_move  # max_move: steps per axis per jump
        self.metas = manifest()

    def partners(self, frames: dict[Pos, np.ndarray], pos: Pos, axis: int) -> list[Pos]:
        """Recorded frames that differ from ``pos`` only along ``axis``, by at most ``max_sep`` steps."""
        other = [a for a in range(3) if a != axis]
        return [q for q in frames if all(q[a] == pos[a] for a in other) and 0 < abs(q[axis] - pos[axis]) <= self.max_sep]

    def estimate(self, frames: dict[Pos, np.ndarray], pos: Pos, steps: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, sim) -> None:
        m = self.metas[sim.volume_id]
        steps = np.array([m.dz, m.dsx, m.dsy])  # known step sizes of the controller's own moves, in DAC
        frames: dict[Pos, np.ndarray] = {(0, 0, 0): sim.image}
        pos: Pos = (0, 0, 0)
        candidates = {pos}
        need = (0,)  # axes that must have a pair at the candidate: focus first, all three once it has moved

        def acquire(p: Pos) -> None:
            frames[p] = sim.acquire(*p)  # raises EpisodeDone when the budget or the area is left

        def visit(p: Pos) -> None:
            """Take the missing partner frames first, so that the candidate itself is the last frame taken."""
            for axis in need:
                if not self.partners(frames, p, axis):
                    acquire(shifted(p, axis, self.probe))
            if p not in frames:
                acquire(p)

        while True:
            visit(pos)
            offset = np.array(pos, float) - np.asarray(self.estimate(frames, pos, steps), float)  # offset from optimum
            jump = -np.round(offset)
            if self.max_move is not None:
                jump = np.clip(jump, -self.max_move, self.max_move)
            target: Pos = tuple(int(v) for v in np.array(pos) + jump)
            if target == pos:
                if self.axes and need == (0,):  # confirm with stigmator pairs before stopping
                    need = (0, 1, 2)
                    continue
                break
            if self.axes:
                need = (0, 1, 2)
            if target in candidates:  # the estimate went back to a place it already left: settle there
                pos = target
                break
            candidates.add(target)
            pos = target
        if sim.rel_pos != pos:
            acquire(pos)
        sim.stop()


class PairController(LoopController):
    """The loop with PairNet (jump only)."""

    def __init__(self, model_path: Path, probe: int = 1, max_sep: int = 2, max_move: float | None = None,
                 device: str | None = None):
        super().__init__(probe, max_sep, max_move)
        self.model = load_pairnet(model_path, device)
        self.device = next(self.model.parameters()).device
        self.crop, self.axes = self.model.crop, self.model.axes

    @torch.no_grad()
    def estimate(self, frames: dict[Pos, np.ndarray], pos: Pos, steps: np.ndarray) -> np.ndarray:
        """Optimum position from every recorded pair that contains ``pos``. A coordinate with pairs along its own
        axis uses only those; otherwise it uses what the other pairs say about it."""
        pairs = [(q, axis) for axis in range(3 if self.axes else 1) for q in self.partners(frames, pos, axis)]
        a = torch.from_numpy(np.stack([frames[pos]] * len(pairs))).to(self.device).float()
        b = torch.from_numpy(np.stack([frames[q] for q, _ in pairs])).to(self.device).float()
        axis = torch.tensor([ax for _, ax in pairs], device=self.device)
        h, w, c = a.shape[1], a.shape[2], self.crop
        out = 0.0
        for oy, ox in (((h - c) // 2, (w - c) // 2), (0, 0), (0, w - c), (h - c, 0), (h - c, w - c)):
            out = out + self.model(a[:, oy:oy + c, ox:ox + c], b[:, oy:oy + c, ox:ox + c], axis)
        out = (out / 5).cpu().numpy()
        est = np.zeros(3)
        ax = np.array([p[1] for p in pairs])
        s = np.array([q[x] - pos[x] for q, x in pairs], float)
        scale = s[:, None] * steps[ax][:, None] / steps[None, :]
        scale[np.arange(len(pairs)), ax] = -s
        optimum = np.array(pos, float)[None, :] - out * scale  # one estimate of the optimum per pair
        for coord in range(3):
            own = ax == coord
            est[coord] = optimum[own, coord].mean() if own.any() else optimum[:, coord].mean()
        return est
