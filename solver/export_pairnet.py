"""Export a focus-pair PairNet (``train_pairnet`` default recipe) to TorchScript and ONNX.

The exported graph is ``forward(a, b) -> (n, 3)``: two ``(n, crop, crop)`` float32 stacks of frame crops in grey
levels (frame A and its focus partner B), the network's three raw outputs (``r, ux, uy``, see ``solver.pairnet``). The
five-crop average of ``ImageReader.pair_out`` stays outside the graph (``solver.aligner`` does it), so any frame of at
least ``crop`` pixels per side can be read.

``ExportPairNet`` reuses the trained modules (convolution stages and head, same weights); only the spectral front
end is rewritten, in two forms that compute the same thing as ``SpectralFrontEnd``:

* ``spectrum="fft"`` (TorchScript): ``torch.fft.fft2`` as in training; only the batch size is taken from the input
  shape instead of ``len(a)`` (which tracing would freeze);
* ``spectrum="dft"`` (ONNX, which has no complex tensors): ``|fft2(x)|^2`` followed by ``fftshift`` written as real
  DFT matrices with the shift folded into their rows, ``Re = C x C' - S x S'``, ``Im = C x S' + S x C'``, evaluated in
  float64 and cast back, so the spectrum is at least as exact as the float32 FFT.

TorchScript: this torch build (2.16) no longer exposes ``torch.jit.trace/save/load`` (TorchScript is deprecated since
2.5); the implementations are still shipped as ``torch.jit._trace.trace`` and ``torch.jit._serialization.save/load``
and are used here. The archive is a standard TorchScript file (``torch.jit.load`` in older torch, ``torch::jit::load``
in libtorch).

    python -m solver.export_pairnet                       # solver/model/pairnet/model.pt
    python -m solver.export_pairnet --model <model.pt> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from solver.data import ROOT
from solver.pairnet import PairNet, load_pairnet

FINAL = Path(__file__).resolve().parent / "model"
TS_NAME, ONNX_NAME, META_NAME = "pairnet_torchscript.pt", "pairnet.onnx", "pairnet_export.json"


class ExportPairNet(nn.Module):
    """``forward(a, b) -> (n, 3)`` of a trained focus-pair ``PairNet`` (``axes=False``); see the module docstring."""

    def __init__(self, net: PairNet, spectrum: str = "fft"):
        super().__init__()
        if net.axes:
            raise ValueError("only focus-pair networks (axes=False) are exported")
        if spectrum not in ("fft", "dft"):
            raise ValueError(spectrum)
        self.spectrum, self.crop, self.blk = spectrum, net.front.crop, net.front.blk
        self.stages, self.head = net.stages, net.head
        self.register_buffer("win", net.front.win.detach().clone())
        self.register_buffer("coords", net.front.coords.detach().clone())
        if spectrum == "dft":
            n = self.crop
            k = torch.arange(n, dtype=torch.float64)
            ang = 2.0 * math.pi * torch.outer(k, k) / n
            perm = (torch.arange(n) + n // 2) % n  # fftshift of the output frequencies
            self.register_buffer("dft_c", torch.cos(ang)[perm].contiguous())
            self.register_buffer("dft_s", torch.sin(ang)[perm].contiguous())

    def power(self, x: torch.Tensor) -> torch.Tensor:
        """``fftshift(|fft2(x)|^2)`` of a ``(n, crop, crop)`` stack."""
        if self.spectrum == "fft":
            return torch.fft.fftshift(torch.fft.fft2(x).abs().square(), dim=(-2, -1))
        xd = x.to(torch.float64)
        c, s = self.dft_c, self.dft_s
        p, q = torch.matmul(c, xd), torch.matmul(s, xd)
        re = torch.matmul(p, c.t()) - torch.matmul(q, s.t())
        im = torch.matmul(p, s.t()) + torch.matmul(q, c.t())
        return (re * re + im * im).to(torch.float32)

    def log_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(dim=(-2, -1), keepdim=True)) * self.win
        p = self.power(x)
        return torch.log(F.avg_pool2d(p.unsqueeze(1), self.blk).squeeze(1) + 1.0)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        la, lb = self.log_spectrum(a), self.log_spectrum(b)
        level = 0.5 * (la + lb).mean(dim=(-2, -1), keepdim=True)
        feats = torch.stack([(la - level) / 4.0, (lb - level) / 4.0, la - lb], dim=1)
        x = torch.cat([feats, self.coords.unsqueeze(0).expand(a.shape[0], -1, -1, -1)], dim=1)
        for i, stage in enumerate(self.stages):
            if i:
                x = F.avg_pool2d(x, 2)
            x = stage(x)
        return self.head(x)


def jit_save(module, path) -> None:
    from torch.jit._serialization import save

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        save(module, str(path))


def jit_load(path, device: str = "cpu"):
    from torch.jit._serialization import load

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return load(str(path), map_location=device)


def export(model_path: Path, out: Path, opset: int = 18) -> dict:
    """Write the TorchScript and ONNX files next to each other; returns the metadata (also written as JSON)."""
    from torch.jit._trace import trace

    net = load_pairnet(model_path, "cpu")
    c = net.crop
    gen = torch.Generator().manual_seed(0)
    a, b = torch.rand(2, c, c, generator=gen) * 255, torch.rand(2, c, c, generator=gen) * 255
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = trace(ExportPairNet(net, "fft").eval(), (a, b), check_trace=False)
    jit_save(ts, out / TS_NAME)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(ExportPairNet(net, "dft").eval(), (a, b), str(out / ONNX_NAME), input_names=["a", "b"],
                          output_names=["out"], dynamic_axes={"a": {0: "n"}, "b": {0: "n"}, "out": {0: "n"}},
                          opset_version=opset, dynamo=False, external_data=False)
    src = Path(model_path).resolve()
    meta = dict(source=(str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src)).replace("\\", "/"), crop=c,
                inputs="a, b: float32 (n, crop, crop), grey levels of frame A and its focus partner B (B = A + s "
                       "focus steps), same crop of both frames",
                output="float32 (n, 3): r = (optimum - A) / (B - A) along focus; ux, uy = (A - optimum) / (B - A) "
                       "in DAC for stigmator X, Y (see solver/pairnet.py)",
                five_crop="the controller averages the outputs over five crops of the frame (centre and four "
                          "corners), outside the graph",
                torchscript=TS_NAME, onnx=ONNX_NAME, onnx_opset=opset, torch=torch.__version__,
                written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / META_NAME).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


# ------------------------------------------------------------------------------------------------------ parity
def real_pairs(n_pairs: int = 48, seed: int = 0, vids: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Focus pairs of real frames as the simulator renders them (``SEMSimulator._render_at``, the frames the
    controller sees; positions on the lattice and in the 2-step margin): two uint8 stacks ``(n, H, W)``."""
    from sem_fastgym import SEMSimulator

    from solver.data import DATA, manifest

    metas = manifest()
    vids = vids or ["vol_03", "vol_12", "vol_14", "vol_21", "vol_30", "vol_38"]
    rng = np.random.default_rng(seed)
    sim = SEMSimulator(DATA, volume_ids=vids, max_steps=50, open_world_margin=2, seed=0)
    A, B = [], []
    for i in range(n_pairs):
        vid = vids[i % len(vids)]
        h = metas[vid].h + 2
        sim.reset(volume_id=vid, start=(0, 0, 0))
        s = int(rng.choice([-2, -1, 1, 2]))
        p = [int(rng.integers(-h, h + 1)) for _ in range(3)]
        p[0] = int(rng.integers(max(-h, -h - s), min(h, h - s) + 1))
        q = (p[0] + s, p[1], p[2])
        A.append(sim._render_at(tuple(p)))
        B.append(sim._render_at(q))
    return np.stack(A), np.stack(B)


def five_crop_reads(fn, A: np.ndarray, B: np.ndarray, crop: int) -> tuple[np.ndarray, np.ndarray]:
    """Raw outputs per crop ``(5, n, 3)`` and their five-crop mean ``(n, 3)``; ``fn(a, b)`` on float32 numpy."""
    from solver.jv_controller import crop_offsets

    a, b = A.astype(np.float32), B.astype(np.float32)
    h, w = a.shape[1:]
    per = np.stack([fn(a[:, oy:oy + crop, ox:ox + crop], b[:, oy:oy + crop, ox:ox + crop])
                    for oy, ox in crop_offsets(h, w, crop)])
    return per, per.mean(0)


def parity(model_path: Path, out: Path, n_pairs: int = 48, device: str | None = None,
           vids: list[str] | None = None) -> dict:
    """Exported models against the PyTorch model on real frame pairs (every crop of every pair): max |diff|."""
    import onnxruntime as ort

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    A, B = real_pairs(n_pairs, vids=vids)
    res = {}
    for dev in dict.fromkeys(["cpu", device]):
        net = load_pairnet(model_path, dev)
        ts = jit_load(out / TS_NAME, dev)

        def torch_fn(m):
            @torch.no_grad()
            def f(a, b):
                return m(torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev)).cpu().numpy()
            return f

        ref_per, ref = five_crop_reads(torch_fn(net), A, B, net.crop)
        ts_per, ts_mean = five_crop_reads(torch_fn(ts), A, B, net.crop)
        res[f"torchscript_{dev}"] = dict(max_abs_diff_per_crop=float(np.abs(ts_per - ref_per).max()),
                                         max_abs_diff_five_crop_mean=float(np.abs(ts_mean - ref).max()))
        if dev == "cpu":
            sess = ort.InferenceSession(str(out / ONNX_NAME), providers=["CPUExecutionProvider"])
            ox_per, ox_mean = five_crop_reads(lambda a, b: sess.run(None, {"a": a, "b": b})[0], A, B, net.crop)
            res["onnx_cpu_vs_torch_cpu"] = dict(max_abs_diff_per_crop=float(np.abs(ox_per - ref_per).max()),
                                                max_abs_diff_five_crop_mean=float(np.abs(ox_mean - ref).max()))
            ref_cpu = ref
        else:
            res["onnx_cpu_vs_torch_" + dev] = dict(max_abs_diff_five_crop_mean=float(np.abs(ox_mean - ref).max()))
            res["torch_cpu_vs_torch_" + dev] = dict(max_abs_diff_five_crop_mean=float(np.abs(ref_cpu - ref).max()))
    res["pairs"] = dict(n=int(len(A)), frame_shape=list(A.shape[1:]), dtype=str(A.dtype),
                        output_range=[float(ref.min()), float(ref.max())])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=str(FINAL / "pairnet" / "model.pt"))
    ap.add_argument("--out", default=str(FINAL))
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--pairs", type=int, default=48, help="real frame pairs for the parity check")
    args = ap.parse_args(argv)
    out = Path(args.out)
    meta = export(Path(args.model), out, args.opset)
    meta["parity"] = parity(Path(args.model), out, args.pairs)
    (out / META_NAME).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta["parity"], indent=1))
    print(f"wrote {out / TS_NAME}, {out / ONNX_NAME}, {out / META_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
