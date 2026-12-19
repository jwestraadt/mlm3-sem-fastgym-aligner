"""Sharpness scores of one frame for the verify stage.

``st_ref``: mean over sigma in (1.5, 2.0, 2.5) of log lambda_min of the frame-averaged structure tensor of
``GaussianBlur(sigma)`` + 3x3 Sobel, no normalisation. lambda_min is the gradient energy along the weakest
direction of the frame, so both defocus and astigmatism lower it. This is the score the final setting uses.

``steer_lmin_s2``: log ``sem_fastgym.features.steer_lmin(img, 2.0)``, SEM-FASTGym's own feature (the same measure at
the single scale sigma = 2); the jump guard uses it, and it remains selectable for the verify stage.

Every value is a natural log, the unit the controller compares.

----------------------------------------------------------------------------------------------------------------------
``st_ref`` (``_ref_lmin`` and ``ref_score``) is ported from ``compute_physics_metrics`` / ``_structure_tensor_eigs`` of
https://github.com/iamkucuk/mic3-fast-sem-autofocus, file ``spikes/3.25-sem-fastgym/controller.py``, commit
2e531068c26ac2d0f8e2969a23acca0ecef5a5a0 (only the fine-scale ``score``; their coarse score, lambda_max score,
ellipticity, search and escapes are not ported). That code is under the MIT License:

MIT License

Copyright (c) 2026 MIC Hackathon 3 Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
----------------------------------------------------------------------------------------------------------------------
"""

from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

REF = "st_ref"
REF_SCALES = (1.5, 2.0, 2.5)
BASE = "steer_lmin_s2"
NAMES = (REF, BASE)


# ------------------------------------------------------------------------------------------- st_ref (MIT, see top)
def _ref_lmin(src: np.ndarray) -> float:
    """lambda_min of E[grad I grad I^T] (3x3 Sobel), as ``_structure_tensor_eigs`` of the source."""
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a = float((gx * gx).mean())
    b = float((gx * gy).mean())
    c = float((gy * gy).mean())
    tr = a + c
    gap = float(np.hypot(a - c, 2.0 * b))
    return max(0.5 * (tr - gap), 1e-12)


def ref_score(img: np.ndarray) -> float:
    """``compute_physics_metrics(img).score``: mean over sigma in (1.5, 2.0, 2.5) of log lambda_min."""
    f32 = np.asarray(img).astype(np.float32)
    logs = [float(np.log(_ref_lmin(cv2.GaussianBlur(f32, (0, 0), s) if s > 0 else f32))) for s in REF_SCALES]
    return float(sum(logs) / len(logs))


# ------------------------------------------------------------------------------------------------------- frontend
def log_scores(img: np.ndarray, names=NAMES) -> dict[str, float]:
    """Log score of each named score for one uint8 frame."""
    out: dict[str, float] = {}
    for n in tuple(names):
        if n == REF:
            out[n] = ref_score(img)
        elif n == BASE:
            from sem_fastgym.features import steer_lmin

            out[n] = math.log(steer_lmin(img, 2.0))
        else:
            raise ValueError(f"unknown score {n!r}; known: {NAMES}")
    return out


_MEMO: dict = {}


def log_score(img: np.ndarray, name: str, memo: bool = True) -> float:
    """One score. ``memo``: remember it per frame content (blake2b of the bytes), so a frame the simulator returns
    again (another episode, same setpoint) is not recomputed; the value is the same function of the same pixels."""
    if not memo:
        return log_scores(img, (name,))[name]
    a = np.ascontiguousarray(img)
    key = (name, a.shape, hashlib.blake2b(a.tobytes(), digest_size=16).digest())
    v = _MEMO.get(key)
    if v is None:
        if len(_MEMO) > 400_000:
            _MEMO.clear()
        v = _MEMO[key] = log_scores(a, (name,))[name]
    return v
