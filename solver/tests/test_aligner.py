"""Essentials of ``solver.aligner`` (fast): image preparation, the run's image accounting, bounds and error handling
on a synthetic microscope, the exported networks against PyTorch on real frame pairs, the verify score, and the
aligner against SEM-FASTGym's ``evaluate_controller`` on a few simulator episodes.

    python -m pytest solver/tests -q

The first five tests need no dataset; the rest are skipped when the SEM-FASTGym dataset is not found.
"""

from __future__ import annotations

import numpy as np
import pytest

from solver.aligner import FINAL, AlignSettings, Aligner, prepare_image
from solver.data import DATA
from solver.export_pairnet import ONNX_NAME, TS_NAME

HAVE_EXPORT = all((FINAL / n).is_file() for n in (TS_NAME, ONNX_NAME))
needs_data = pytest.mark.skipif(not (DATA / "volumes.csv").is_file(), reason="SEM-FASTGym dataset not found")

STEP = (20.0, 60.0, 60.0)


def test_prepare_image():
    big16 = (np.arange(400 * 500) % 65536).astype(np.uint16).reshape(400, 500)
    out = prepare_image(big16)
    assert out.shape == (388, 388) and out.dtype == np.uint8
    assert out[0, 0] == big16[6, 56] // 256  # centre crop
    f = prepare_image(np.full((300, 320), 300.7))
    assert f.shape == (300, 320) and f.dtype == np.uint8 and f.max() == 255
    assert prepare_image(np.zeros((388, 388, 3), np.uint8)).shape == (388, 388)
    u8 = np.random.default_rng(0).integers(0, 256, (388, 388), dtype=np.uint8)
    assert np.array_equal(prepare_image(u8), u8)
    with pytest.raises(ValueError):
        prepare_image(np.zeros((200, 200), np.uint8))


class FakeScope:
    """Synthetic microscope: a fixed texture blurred by the distance from a hidden optimum (focus isotropic,
    stigmators anisotropic); records every coil command. ``fail_at``: grab number that raises."""

    def __init__(self, opt=(2, -1, 1), fail_at: int | None = None):
        import cv2

        self.cv2, self.opt, self.fail_at = cv2, opt, fail_at
        rng = np.random.default_rng(1)
        self.tex = cv2.GaussianBlur(rng.normal(128, 40, (388, 388)).astype(np.float32), (0, 0), 1.0)
        self.focus, self.fine, self.sx, self.sy = 30000.0, 5.0, 0.0, 0.0
        self.commands, self.grabs = [], 0

    def get_focus(self):
        return self.focus, self.fine

    def set_focus_safe(self, coarse, fine):
        assert fine == 5.0  # fine focus passed through
        self.focus = float(coarse)
        self.commands.append(self.setting())

    def get_stigmation(self):
        return self.sx, self.sy

    def set_stigmation(self, x, y):
        self.sx, self.sy = float(x), float(y)
        self.commands.append(self.setting())

    def setting(self):
        return (self.focus, self.sx, self.sy)

    def grab(self, roi=None):
        self.grabs += 1
        if self.fail_at is not None and self.grabs == self.fail_at:
            raise RuntimeError("detector timeout")
        d = [(self.focus - 30000.0) / STEP[0] - self.opt[0], self.sx / STEP[1] - self.opt[1],
             self.sy / STEP[2] - self.opt[2]]
        sx = 0.6 + abs(d[0]) + 0.8 * abs(d[1])
        sy = 0.6 + abs(d[0]) + 0.8 * abs(d[2])
        img = self.cv2.GaussianBlur(self.tex, (0, 0), sigmaX=sx, sigmaY=sy)
        return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def aligner():
    return Aligner.from_final("torch")


@pytest.mark.parametrize("cap", [3, 8, 20])
def test_accounting(aligner, cap):
    scope = FakeScope()
    res = aligner.run(scope, scope.grab, AlignSettings(step=STEP, max_images=cap))
    shots = [e for e in res.log if "image" in e]
    assert res.status in ("converged", "budget"), res.error
    assert res.images == len(shots) == scope.grabs <= cap
    assert res.start_setting == (30000.0, 0.0, 0.0)
    assert res.final_setting == scope.setting()
    assert res.final_setting == tuple(res.start_setting[i] + res.final_position[i] * STEP[i] for i in range(3))
    for e in shots:  # each image was taken where the log says
        assert (e["focus"], e["stig_x"], e["stig_y"]) == tuple(30000.0 * (i == 0) + e["pos"][i] * STEP[i]
                                                               for i in range(3))


def test_bounds_refuse_first_move(aligner):
    scope = FakeScope()
    res = aligner.run(scope, scope.grab, AlignSettings(step=STEP, max_images=20, max_offset=(0, 0, 0)))
    assert res.status == "out_of_bounds" and res.images == 1 and not scope.commands
    assert "refused" in res.log[-1] and res.final_setting == res.start_setting


def test_bounds(aligner):
    scope = FakeScope(opt=(3, 2, -2))
    s = AlignSettings(step=STEP, max_images=20, max_offset=(1, 1, 1), focus_range=(30000.0 - 20.0, 30000.0 + 40.0))
    res = aligner.run(scope, scope.grab, s)
    for f, x, y in scope.commands:  # never commanded outside the bounds
        assert 29980.0 <= f <= 30040.0 and abs(x) <= 60.0 and abs(y) <= 60.0
    if res.status == "out_of_bounds":
        assert "refused" in res.log[-1]
        assert res.final_setting == scope.setting()


@pytest.mark.parametrize("fail_at", [1, 3])
def test_interface_error(aligner, fail_at):
    scope = FakeScope(fail_at=fail_at)
    res = aligner.run(scope, scope.grab, AlignSettings(step=STEP, max_images=20))
    assert res.status == "interface_error" and "detector timeout" in res.error
    assert res.images == fail_at - 1


def _reader(backend: str):
    from solver.aligner import OnnxReader, TorchScriptReader, torch_reader

    if backend == "torch":
        return torch_reader(FINAL / "pairnet" / "model.pt")
    return TorchScriptReader(FINAL / TS_NAME) if backend == "torchscript" else OnnxReader(FINAL / ONNX_NAME)


@pytest.mark.parametrize("backend", ["torch", "torchscript", "onnx"])
def test_verify_score_same_on_every_backend(backend):
    """Every backend's reader gives the st_ref of ``solver.st_score`` for a frame, and st_ref is the mean over its
    three scales of the log of the smallest structure-tensor eigenvalue."""
    import cv2

    from solver.st_score import REF_SCALES, _ref_lmin, ref_score

    if backend != "torch" and not HAVE_EXPORT:
        pytest.skip("exports missing")
    img = FakeScope().grab()
    want = ref_score(img)
    assert _reader(backend).vsharp(img, "st_ref") == want
    logs = [np.log(_ref_lmin(cv2.GaussianBlur(img.astype(np.float32), (0, 0), s))) for s in REF_SCALES]
    assert want == pytest.approx(float(np.mean(logs)), rel=1e-12)
    blurred = cv2.GaussianBlur(img, (0, 0), 2.0)
    assert ref_score(blurred) < want  # blur lowers the score


@needs_data
@pytest.mark.skipif(not HAVE_EXPORT, reason="exports missing")
def test_export_parity():
    from solver.export_pairnet import parity

    p = parity(FINAL / "pairnet" / "model.pt", FINAL, n_pairs=4, vids=["vol_05", "vol_30"])
    assert p["torchscript_cpu"]["max_abs_diff_per_crop"] < 1e-4
    assert p["onnx_cpu_vs_torch_cpu"]["max_abs_diff_per_crop"] < 1e-3


@needs_data
def test_matches_benchmark():
    """The aligner, driven through the microscope interface on the simulator, ends every episode exactly as
    SEM-FASTGym's ``evaluate_controller`` does with the same controller."""
    from solver.aligner import reproduce

    r = reproduce(["vol_05", "vol_30"], starts=2, caps=(15,), backends=("torch",))["torch_cap15"]
    assert r["identical"] == r["episodes"] == 4, r["differences"]


@needs_data
def test_verify_stage_uses_st_ref():
    """In a run with the final setting the verify stage scores frames with st_ref, and each image's logged
    ``verify_score`` is the st_ref of that frame."""
    from sem_fastgym import SEMSimulator

    from solver.aligner import SimulatorMicroscope, load_final_config, verify_feat
    from solver.st_score import ref_score

    reader = _reader("torch")
    al = Aligner(load_final_config(), reader)
    assert verify_feat(al.cfg) == "st_ref" and not al.cfg.evidence
    calls, orig = [], reader.vsharp

    def spy(img, name):
        calls.append(name)
        return orig(img, name)

    reader.vsharp = spy
    sim = SEMSimulator(DATA, volume_ids=["vol_05"], max_steps=20, open_world_margin=2, seed=0)
    sim.reset(volume_id="vol_05", start=(2, -2, 1))
    scope = SimulatorMicroscope(sim)
    frames = []

    def grab(roi=None):
        frames.append(scope.grab_image(roi))
        return frames[-1]

    res = al.run(scope, grab, AlignSettings(step=scope.steps(), max_images=20))
    assert res.status in ("converged", "budget"), res.error
    assert calls and set(calls) == {"st_ref"}
    shots = [e for e in res.log if "image" in e]
    assert len(shots) == len(frames)
    for e, img in zip(shots, frames):
        assert e["verify_score"] == round(ref_score(prepare_image(img)), 6)
