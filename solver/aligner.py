"""Deployable auto-aligner for SEM focus and stigmator X/Y: the v2 jump-then-verify controller on a microscope.

What runs: ``solver.jv2_controller.JV2Controller`` unchanged (v1's jump with the pair network, sharpness verification
and budget handling; v2's jump guard and, if the setting turns it on, network evidence at the stop; the verify score
the setting names), with one fixed setting
(``solver/model/config.json``) and the final pair network
(``solver/model/pairnet/model.pt``, or its TorchScript / ONNX export from ``solver.export_pairnet``). The aligner only
gives the controller a microscope where the benchmark gives it the simulator.

Microscope side, modelled on SEM-FASTGym's ``scripts/afas_rl_v2.py``: an object implementing ``SEMInterface``
(``get_focus() -> (coarse, fine)``, ``set_focus_safe(coarse, fine)``, ``get_stigmation() -> (x, y)``,
``set_stigmation(x, y)``, instrument units such as DAC) and a callback ``grab_image_fn(roi) -> 2D array``. The
controller works on a lattice: one step along an axis is ``AlignSettings.step`` instrument units (focus, stigmator X,
stigmator Y) and positions count from where the run starts. Only coarse focus is moved; fine focus is passed through.

Accounting as in the benchmark: every image counts, the start image included, and ``max_images`` is the cap the
controller plans with (budget-aware: it never takes an image it cannot follow with a return, and some of its rules
depend on the cap). Setting the coils costs nothing; ``settle_s`` waits after a move before the image.

How a run ends (``AlignResult.status``):

* ``converged``: the controller stopped; the instrument is left at its choice (the last image is taken there unless
  the cap was used up, in which case it stays at the last imaged setting, as in the benchmark);
* ``budget``: the controller asked for an image beyond ``max_images`` (the budget-aware controller does not);
* ``out_of_bounds``: the controller asked for a setting outside the optional bounds; the aligner did not move there;
* ``interface_error``: the microscope raised (``AlignResult.error``); the coils may already have been set.

Verify score (config-driven, ``JV2Config.verify_feat`` in ``config.json``): ``lmin`` = steer_lmin_s2 (log
``steer_lmin(img, 2.0)``, SEM-FASTGym's feature, still selectable), or ``st_ref`` of ``solver.st_score``, computed
from each acquired frame at run time by ``solver.st_score.log_score``, the same function the score tables used in
tuning were built with. ``st_ref`` is another hackathon team's structure-tensor score, ported from
https://github.com/iamkucuk/mic3-fast-sem-autofocus under the MIT License (copyright notice and permission notice in
``solver/st_score.py``). The jump and its guard keep steer_lmin_s2 either way. With a score other than ``lmin`` each
image's log entry also carries ``verify_score`` (that score of the frame, as the verify stage compares it).

Units caveat (inferred from how the network is trained, not tested on another instrument): the pair network's
stigmator reads are ratios of stigmator to focus offsets in the DAC units of the dataset's instrument (Hitachi
SU7000), so ``step`` must be given in those units, or in units with the same focus/stigmator scale ratio, for the
jump's stigmator estimates to be scaled right. Images should look like the dataset's: 388 x 388 grey frames (larger
frames are centre-cropped to that, smaller ones must still be at least the network crop of 256).

    from solver.aligner import AlignSettings, Aligner
    aligner = Aligner.from_final(backend="onnx")          # "torch" (model.pt), "torchscript" or "onnx"
    result = aligner.run(sem, grab_image_fn, AlignSettings(step=(20.0, 60.0, 60.0), max_images=20))
    result.status, result.final_setting, result.log

    python -m solver.aligner --self-check
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from solver.data import VolumeMeta

FINAL = Path(__file__).resolve().parent / "model"
SESSION = "microscope"  # the controller's volume id for a microscope session
IMAGE_HW = (388, 388)  # frame size of the dataset the network was trained on
NEUTRAL_FOCUS_DAC = 30000.0  # SEMSimulator's focus DAC at the start of an episode (its SEMInterface layer)


# ------------------------------------------------------------------------------------------- microscope interface
class SEMInterface(Protocol):
    """Minimal hardware protocol (as ``afas_rl_v2.SEMInterface``, without ``get_mag``)."""

    def get_focus(self) -> tuple[float, float]:
        """Return ``(coarse_focus, fine_focus)``."""
        ...

    def set_focus_safe(self, coarse: float, fine: float) -> None:
        """Command coarse/fine focus."""
        ...

    def get_stigmation(self) -> tuple[float, float]:
        """Return ``(stig_x, stig_y)``."""
        ...

    def set_stigmation(self, stig_x: float, stig_y: float) -> None:
        """Command stigmator X and Y."""
        ...


@dataclass
class AlignSettings:
    """Per-run settings. ``step``: instrument units per lattice step for (focus, stigmator X, stigmator Y).
    Bounds (optional, instrument units, absolute): ``focus_range``, ``stig_x_range``, ``stig_y_range`` as (min, max);
    ``max_offset``: at most this many lattice steps from the start setting, per axis."""

    step: tuple[float, float, float]
    max_images: int = 20
    focus_range: tuple[float, float] | None = None
    stig_x_range: tuple[float, float] | None = None
    stig_y_range: tuple[float, float] | None = None
    max_offset: tuple[int, int, int] | None = None
    settle_s: float = 0.0
    roi: object = None
    image_hw: tuple[int, int] | None = IMAGE_HW

    def __post_init__(self):
        if len(self.step) != 3 or not all(float(s) > 0 for s in self.step):
            raise ValueError(f"step must be three positive sizes (focus, stig X, stig Y), got {self.step!r}")
        if int(self.max_images) < 1:
            raise ValueError("max_images must be >= 1")


@dataclass
class AlignResult:
    status: str  # converged | budget | out_of_bounds | interface_error
    start_setting: tuple[float, float, float]  # (coarse focus, stig X, stig Y) at the start
    final_setting: tuple[float, float, float]  # where the aligner left the coils
    final_position: tuple[int, int, int]  # lattice steps from the start (focus, stig X, stig Y)
    images: int
    seconds: float
    log: list[dict] = field(default_factory=list)  # one entry per image (and per refused request)
    controller: dict = field(default_factory=dict)  # the controller's episode info (jump end, stop reason, ...)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def prepare_image(img, hw: tuple[int, int] | None = IMAGE_HW, min_side: int = 256) -> np.ndarray:
    """A grabbed frame as the network and sharpness expect it: 2D uint8 grey levels, centre-cropped to ``hw`` when
    larger (as ``afas_rl_v2.prepare_roi``; colour converted to grey, uint16 divided by 256, other types rounded and
    clipped to 0..255). A 2D uint8 frame of the right size is returned as is."""
    import cv2

    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3 and a.shape[2] in (3, 4):
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY if a.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if a.ndim != 2:
        raise ValueError(f"expected a 2D grey image, got shape {a.shape}")
    if hw is not None:
        h, w = a.shape
        th, tw = min(h, hw[0]), min(w, hw[1])
        top, left = (h - th) // 2, (w - tw) // 2
        a = a[top:top + th, left:left + tw]
    if a.dtype == np.uint16:
        a = (a // 256).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if min(a.shape) < min_side:
        raise ValueError(f"image {a.shape} is smaller than the network crop ({min_side} px)")
    return np.ascontiguousarray(a)


# ---------------------------------------------------------------------------------------------------- readers
def torch_reader(model_path: Path, device: str | None = None):
    """The benchmark's reader (``solver.jv_controller.ImageReader``) on a ``model.pt`` (its ``vsharp`` is
    ``solver.st_score.log_score``, memoised per frame content)."""
    from solver.jv_controller import ImageReader

    return ImageReader(Path(model_path), device)


class _VerifyScore:
    """``vsharp(img, name)``: the verify-stage score ``name`` (``JV2Config.verify_feat``, e.g. ``st_ref``) of one
    frame, computed from the frame by ``solver.st_score.log_score`` (``st_ref``: ported under the MIT License, notice in
    ``solver/st_score.py``). Same value as ``ImageReader.vsharp``; not memoised across frames."""

    def vsharp(self, img: np.ndarray, name: str) -> float:
        from solver.st_score import log_score

        return log_score(img, name, memo=False)


class TorchScriptReader(_VerifyScore):
    """Sharpness and five-crop pair reads (as ``ImageReader``) from the TorchScript export."""

    def __init__(self, path: Path, crop: int = 256, device: str | None = None):
        import torch
        from sem_fastgym.features import steer_lmin

        from solver.export_pairnet import jit_load

        self._lmin = steer_lmin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.crop = jit_load(path, self.device), crop

    def sharp(self, img: np.ndarray) -> float:
        return math.log(self._lmin(img, 2.0))

    def pair_out(self, a_imgs: list, b_imgs: list) -> np.ndarray:
        import torch

        from solver.jv_controller import crop_offsets

        with torch.no_grad():
            a = torch.from_numpy(np.stack(a_imgs)).to(self.device).float()
            b = torch.from_numpy(np.stack(b_imgs)).to(self.device).float()
            h, w, c = a.shape[1], a.shape[2], self.crop
            out = 0.0
            for oy, ox in crop_offsets(h, w, c):
                out = out + self.model(a[:, oy:oy + c, ox:ox + c], b[:, oy:oy + c, ox:ox + c])
            return (out / 5).cpu().numpy()


class OnnxReader(_VerifyScore):
    """Sharpness and five-crop pair reads from the ONNX export (onnxruntime, CPU by default)."""

    def __init__(self, path: Path, crop: int = 256, providers: list[str] | None = None):
        import onnxruntime as ort
        from sem_fastgym.features import steer_lmin

        self._lmin = steer_lmin
        self.session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self.crop = crop

    def sharp(self, img: np.ndarray) -> float:
        return math.log(self._lmin(img, 2.0))

    def pair_out(self, a_imgs: list, b_imgs: list) -> np.ndarray:
        from solver.jv_controller import crop_offsets

        a = np.stack(a_imgs).astype(np.float32)
        b = np.stack(b_imgs).astype(np.float32)
        h, w, c = a.shape[1], a.shape[2], self.crop
        out = np.zeros((len(a), 3), np.float32)
        for oy, ox in crop_offsets(h, w, c):
            out += self.session.run(None, {"a": np.ascontiguousarray(a[:, oy:oy + c, ox:ox + c]),
                                           "b": np.ascontiguousarray(b[:, oy:oy + c, ox:ox + c])})[0]
        return out / 5


# ----------------------------------------------------------------------------------------- the controller's view
class _End(Exception):
    """The run ends without the controller's stop (budget, bounds, interface error)."""


class _Session:
    """What the controller knows of the simulator (``SEMSimulator``'s episode API: ``image``, ``steps``,
    ``max_steps``, ``rel_pos``, ``acquire``, ``stop``, ``volume_id``), on a microscope."""

    volume_id = SESSION

    def __init__(self, sem: SEMInterface, grab: Callable, s: AlignSettings, sharp: Callable,
                 vscore: Callable | None = None):
        self.sem, self.grab_fn, self.s, self.sharp = sem, grab, s, sharp
        self.vscore = vscore  # the verify score of a frame (logged only; None: steer_lmin_s2 is the verify score)
        self.max_steps, self.steps, self.rel_pos = int(s.max_images), 0, (0, 0, 0)
        self.status: str | None = None
        self.error: str | None = None
        self.log: list[dict] = []
        self.t0 = time.time()
        self.start, self.fine, self.image = (math.nan,) * 3, 0.0, None

    def begin(self) -> None:
        """Read the start setting and take the start image (image 1)."""
        try:
            coarse, self.fine = self.sem.get_focus()
            sx, sy = self.sem.get_stigmation()
            self.start = (float(coarse), float(sx), float(sy))
            self.image = self._grab()
        except Exception as e:  # noqa: BLE001
            self.status, self.error = "interface_error", f"{type(e).__name__}: {e}"
            self.log.append(dict(error=self.error, pos=[0, 0, 0], t=round(time.time() - self.t0, 3)))
            raise _End() from e

    def setting(self, p) -> tuple[float, float, float]:
        return tuple(self.start[i] + p[i] * float(self.s.step[i]) for i in range(3))

    def allowed(self, p) -> bool:
        s = self.s
        if s.max_offset is not None and any(abs(p[i]) > s.max_offset[i] for i in range(3)):
            return False
        v = self.setting(p)
        for x, r in zip(v, (s.focus_range, s.stig_x_range, s.stig_y_range)):
            if r is not None and not (r[0] <= x <= r[1]):
                return False
        return True

    def _grab(self) -> np.ndarray:
        img = prepare_image(self.grab_fn(self.s.roi), self.s.image_hw)
        self.steps += 1
        v = self.setting(self.rel_pos)
        e = dict(image=self.steps, pos=list(self.rel_pos), focus=v[0], stig_x=v[1], stig_y=v[2],
                 log_sharpness=round(float(self.sharp(img)), 6), t=round(time.time() - self.t0, 3))
        if self.vscore is not None:
            e["verify_score"] = round(float(self.vscore(img)), 6)
        self.log.append(e)
        return img

    def acquire(self, rz: int, rx: int, ry: int) -> np.ndarray:
        p = (int(rz), int(rx), int(ry))
        if self.status is not None:
            raise _End()
        if self.steps >= self.max_steps:
            self.status = "budget"
        elif not self.allowed(p):
            self.status = "out_of_bounds"
        if self.status is not None:
            self.log.append(dict(refused=list(p), reason=self.status, t=round(time.time() - self.t0, 3)))
            raise _End()
        try:
            new, old = self.setting(p), self.setting(self.rel_pos)
            if new[0] != old[0]:
                self.sem.set_focus_safe(new[0], self.fine)
            if new[1:] != old[1:]:
                self.sem.set_stigmation(new[1], new[2])
            self.rel_pos = p
            if self.s.settle_s > 0:
                time.sleep(self.s.settle_s)
            return self._grab()
        except Exception as e:  # noqa: BLE001 - any microscope failure ends the run, reported in the result
            self.status, self.error = "interface_error", f"{type(e).__name__}: {e}"
            self.log.append(dict(error=self.error, pos=list(p), t=round(time.time() - self.t0, 3)))
            raise _End() from e

    def stop(self) -> None:
        if self.status is None:
            self.status = "converged"


# ------------------------------------------------------------------------------------------------------ aligner
def load_final_config(path: Path | None = None):
    from solver.jv2_controller import JV2Config

    d = json.loads(Path(path or FINAL / "config.json").read_text(encoding="utf-8"))
    return JV2Config.from_dict(d.get("config", d))


def needs_own(cfg) -> bool:
    srcs = (cfg.stig_src, cfg.focus_src)
    return bool((cfg.evidence or cfg.record) and ("own" in srcs or "both" in srcs))


def verify_feat(cfg) -> str:
    """The verify-stage score of a setting: ``lmin`` (steer_lmin_s2) or an ``solver.st_score`` name such as st_ref."""
    return getattr(cfg, "verify_feat", "lmin") if cfg.mode != "jump" else "lmin"


class Aligner:
    """The v2 controller with one setting and one pair-network reader; ``run`` aligns one field of view."""

    def __init__(self, cfg, reader):
        if needs_own(cfg) and not getattr(reader, "has_own", False):
            raise ValueError("this setting reads the own-axis network, which the reader does not have")
        if verify_feat(cfg) != "lmin" and not hasattr(reader, "vsharp"):
            raise ValueError(f"this setting verifies with {verify_feat(cfg)!r}; the reader has no vsharp")
        self.cfg, self.reader = cfg, reader

    @classmethod
    def from_final(cls, backend: str = "torch", device: str | None = None, root: Path = FINAL,
                   config: Path | None = None) -> "Aligner":
        """The final setting and network; ``backend``: torch (``pairnet/model.pt``), torchscript or onnx.
        ``config``: another setting file (default ``root / "config.json"``)."""
        from solver.export_pairnet import ONNX_NAME, TS_NAME

        cfg = load_final_config(Path(config) if config is not None else root / "config.json")
        if backend == "torch":
            reader = torch_reader(root / "pairnet" / "model.pt", device)
        elif backend == "torchscript":
            reader = TorchScriptReader(root / TS_NAME, device=device)
        elif backend == "onnx":
            reader = OnnxReader(root / ONNX_NAME)
        else:
            raise ValueError(f"unknown backend {backend!r}")
        return cls(cfg, reader)

    def controller(self, step) -> object:
        """A ``JV2Controller`` whose only 'volume' is this session, with the session's step sizes (the controller
        scales the network's cross-axis reads by their ratio). Built without the dataset manifest, which
        ``LoopController`` would otherwise read."""
        import solver.controller as base
        from solver.jv2_controller import JV2Controller

        saved = base.manifest
        base.manifest = dict
        try:
            ctl = JV2Controller(self.reader, self.cfg)
        finally:
            base.manifest = saved
        ctl.metas = {SESSION: VolumeMeta(vid=SESSION, grid=0, dz=float(step[0]), dsx=float(step[1]),
                                         dsy=float(step[2]), mag=None)}
        return ctl

    def run(self, sem: SEMInterface, grab_image_fn: Callable, settings: AlignSettings) -> AlignResult:
        t0 = time.time()
        vf = verify_feat(self.cfg)
        ses = _Session(sem, grab_image_fn, settings, self.reader.sharp,
                       None if vf == "lmin" else (lambda img: self.reader.vsharp(img, vf)))
        ctl = self.controller(settings.step)
        try:
            ses.begin()
            ctl(ses)
        except _End:
            pass
        info = dict(ctl.log[-1]) if ctl.log else {}
        if info.get("jump_end") is not None:
            info["jump_end"] = list(info["jump_end"])
        return AlignResult(status=ses.status or "converged", start_setting=ses.start,
                           final_setting=ses.setting(ses.rel_pos), final_position=ses.rel_pos, images=ses.steps,
                           seconds=time.time() - t0, log=ses.log, controller=info, error=ses.error)


# ------------------------------------------------------------------------------------- simulator-backed microscope
class SimulatorMicroscope:
    """``SEMInterface`` on a reset ``SEMSimulator`` episode, for checks: setting the coils is free; every grab after
    the first (the start frame, already step 1 of the episode) is one simulator acquisition at the set point, as on a
    microscope where only images cost. Coil values are the simulator's DAC (focus around 30000, stigmators around 0,
    relative to the episode start). A move beyond the open area or the cap raises the simulator's ``EpisodeDone``."""

    def __init__(self, sim):
        self.sim = sim
        self.dac, _ = sim._dac_params(sim.volume_id)  # (focus, stig X, stig Y) DAC per lattice step
        self.target = list(sim.rel_pos)
        self.fine, self.first = 0.0, True

    def steps(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.dac)

    def get_focus(self) -> tuple[float, float]:
        return NEUTRAL_FOCUS_DAC + self.target[0] * self.dac[0], self.fine

    def set_focus_safe(self, coarse: float, fine: float) -> None:
        self.fine = float(fine)
        self.target[0] = int(round((float(coarse) - NEUTRAL_FOCUS_DAC) / self.dac[0]))

    def get_stigmation(self) -> tuple[float, float]:
        return self.target[1] * self.dac[1], self.target[2] * self.dac[2]

    def set_stigmation(self, stig_x: float, stig_y: float) -> None:
        self.target[1] = int(round(float(stig_x) / self.dac[1]))
        self.target[2] = int(round(float(stig_y) / self.dac[2]))

    def grab_image(self, roi=None) -> np.ndarray:
        if self.first and tuple(self.target) == self.sim.rel_pos:
            self.first = False
            return self.sim.image
        self.first = False
        return self.sim.acquire(*self.target)


def episode_via_aligner(aligner: Aligner, sim, vid: str, start: tuple, max_images: int) -> tuple[dict, AlignResult]:
    """One benchmark episode run by the aligner through ``SimulatorMicroscope`` (``sim`` is reset here to ``vid`` at
    ``start``); the result in the benchmark's terms (final offset from the optimum, images, outcome; the aligner's
    ``budget`` is the simulator's ``truncated``)."""
    sim.reset(volume_id=vid, start=tuple(start))
    scope = SimulatorMicroscope(sim)
    res = aligner.run(scope, scope.grab_image, AlignSettings(step=scope.steps(), max_images=max_images))
    if res.status == "budget" and not sim.done:
        outcome, final = "truncated", tuple(s + p for s, p in zip(start, sim.rel_pos))
    else:
        r = sim.result if sim.done else sim.stop()
        outcome, final = r.outcome, r.final_offset
    return dict(final=tuple(int(v) for v in final), steps=int(sim.steps), outcome=outcome), res


def reproduce(vids: list[str], starts: int, caps: tuple, backends: tuple = ("torch",), seed: int = 0) -> dict:
    """``evaluate_controller`` with ``JV2Controller`` (final network, final setting) against the aligner driven through
    ``SimulatorMicroscope`` on the same starts: share of identical episodes (final position, images, outcome)."""
    from sem_fastgym import SEMSimulator, evaluate_controller

    from solver.data import DATA
    from solver.jv2_controller import JV2Controller
    from solver.jv_controller import ImageReader

    cfg = load_final_config()
    out = {}
    aligners = {b: Aligner.from_final(b) for b in backends}
    for N in caps:
        ctl = JV2Controller(ImageReader(FINAL / "pairnet" / "model.pt"), cfg)
        ref = evaluate_controller(ctl, DATA, volumes=vids, max_steps=N, max_starts_per_volume=starts, seed=seed)
        sim = SEMSimulator(DATA, volume_ids=vids, max_steps=N, open_world_margin=2, seed=seed)
        for b, al in aligners.items():
            same, diffs, n_succ = 0, [], 0
            for e in ref["episodes"]:
                got, _ = episode_via_aligner(al, sim, e["volume_id"], tuple(e["start_offset"]), N)
                want = dict(final=tuple(e["final_offset"]), steps=e["steps"], outcome=e["outcome"])
                same += got == want
                n_succ += got["outcome"] == "success"
                if got != want and len(diffs) < 5:
                    diffs.append(dict(volume=e["volume_id"], start=list(e["start_offset"]), benchmark=want, aligner=got))
            out[f"{b}_cap{N}"] = dict(episodes=len(ref["episodes"]), identical=same,
                                      share=same / len(ref["episodes"]), benchmark_success=ref["exact_success"],
                                      aligner_success=n_succ / len(ref["episodes"]), differences=diffs)
    return out


# ------------------------------------------------------------------------------------------------- self-check
SELF_CHECK_VOLUMES = ["vol_05", "vol_13", "vol_15", "vol_21", "vol_30", "vol_38"]  # 4 sessions, grids 7, 9, 11


def self_check(starts: int = 6, caps: tuple = (10, 50), pairs: int = 24, write: bool = True,
               vids: list[str] | None = None, out_name: str = "self_check.json") -> int:
    """Offline check without hardware: files, exported models against PyTorch on real frame pairs, and the aligner
    against ``evaluate_controller`` on a sample of starts (``starts`` per volume of ``vids``)."""
    from solver.export_pairnet import ONNX_NAME, TS_NAME, parity

    t0 = time.time()
    files = {n: FINAL / n for n in ("config.json", "pairnet/model.pt", TS_NAME, ONNX_NAME)}
    missing = [n for n, p in files.items() if not p.is_file()]
    if missing:
        print(f"SELF-CHECK FAILED: missing {missing} under {FINAL}")
        return 1
    cfg = load_final_config()
    report = dict(config=dict(evidence=cfg.evidence, stig_src=cfg.stig_src, focus_src=cfg.focus_src,
                              guard=cfg.guard, needs_own=needs_own(cfg), verify_feat=verify_feat(cfg)))
    report["export_parity"] = parity(FINAL / "pairnet" / "model.pt", FINAL, n_pairs=pairs)
    vids = vids or SELF_CHECK_VOLUMES
    report["sample"] = dict(volumes=vids, starts_per_volume=starts, caps=list(caps), seed=0)
    report["reproduce"] = reproduce(vids, starts, caps, backends=("torch", "torchscript", "onnx"))
    report["seconds"] = time.time() - t0
    par = report["export_parity"]
    # export against PyTorch on the same device (the other entries are CPU-vs-GPU differences, for information)
    worst = max(v["max_abs_diff_per_crop"] for k, v in par.items()
                if k.startswith("torchscript_") or k == "onnx_cpu_vs_torch_cpu")
    ok_export = worst < 1e-3
    ok_torch = all(v["identical"] == v["episodes"] for k, v in report["reproduce"].items() if k.startswith("torch_"))
    ok_other = all(v["share"] >= 0.95 for v in report["reproduce"].values())
    report["pass"] = {"export max |diff| < 1e-3": ok_export, "torch backend: all episodes identical": ok_torch,
                      "every backend: >= 95% of episodes identical": ok_other}
    if write:
        (FINAL / out_name).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"Setting  : solver/model/config.json (verify score={verify_feat(cfg)}, evidence={cfg.evidence}, "
          f"stig reads={cfg.stig_src}, own-axis network needed={needs_own(cfg)})")
    for k, v in par.items():
        if k != "pairs":
            print(f"Export   : {k:<28s} " + "  ".join(f"{m}={x:.3g}" for m, x in v.items()))
    print(f"Export   : {par['pairs']['n']} real focus pairs, frames {par['pairs']['frame_shape']} {par['pairs']['dtype']}")
    for k, v in report["reproduce"].items():
        print(f"Episodes : {k:<18s} {v['identical']}/{v['episodes']} identical to evaluate_controller "
              f"(success {100 * v['benchmark_success']:.1f}% vs {100 * v['aligner_success']:.1f}%)")
    print(f"Time     : {report['seconds']:.0f}s")
    good = ok_export and ok_torch and ok_other
    print("SELF-CHECK OK" if good else f"SELF-CHECK FAILED: {report['pass']}")
    return 0 if good else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deployable SEM focus/stigmator aligner (v2 jump-then-verify)")
    ap.add_argument("--self-check", action="store_true",
                    help="offline check: exported networks vs PyTorch, aligner vs evaluate_controller on the simulator")
    ap.add_argument("--starts", type=int, default=6, help="self-check: random starts per volume (6 volumes)")
    ap.add_argument("--caps", type=int, nargs="*", default=[10, 50], help="self-check: image caps")
    ap.add_argument("--pairs", type=int, default=24, help="self-check: real frame pairs for the export parity")
    ap.add_argument("--volumes", nargs="*", default=None,
                    help="self-check: volumes for the episode comparison ('all' = all 40; default 6 volumes)")
    ap.add_argument("--out", default="self_check.json", help="self-check: report file, written next to the model")
    args = ap.parse_args(argv)
    if args.self_check:
        vids = args.volumes
        if vids == ["all"]:
            from solver.data import manifest

            vids = sorted(manifest())
        return self_check(args.starts, tuple(args.caps), args.pairs, vids=vids, out_name=args.out)
    ap.print_help()
    print("\nImport Aligner and pass your microscope's SEMInterface adapter and grab_image_fn, or run --self-check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
