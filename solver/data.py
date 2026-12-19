"""Where SEM-FASTGym and its dataset are, the volume manifest, and (for training) volumes cached as dense arrays.

By default the SEM-FASTGym clone is expected at ``<this repo>/SEM-FASTGym`` with the dataset under
``data/sem_fastgym_v1``. Two environment variables override that:

* ``SEM_FASTGYM``: the SEM-FASTGym clone (for ``configs/folds_cv5.json``);
* ``SEM_FASTGYM_DATA``: the extracted dataset folder (the one that holds ``volumes.csv``).

A volume is a cube of micrographs indexed ``[iz + h, ix + h, iy + h]`` with the expert optimum at ``(0, 0, 0)``.
Training reads volumes from a cache of one ``.npy`` per volume; build it once (about 3.8 GB):

    python -m solver.data
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM") or ROOT / "SEM-FASTGym")
DATA = Path(os.environ.get("SEM_FASTGYM_DATA") or REPO / "data" / "sem_fastgym_v1")
FOLDS = REPO / "configs" / "folds_cv5.json"
CACHE = ROOT / "cache" / "volumes"


@dataclass(frozen=True)
class VolumeMeta:
    vid: str
    grid: int  # lattice side length (7, 9 or 11)
    dz: float  # focus DAC per lattice step
    dsx: float  # stigmator X DAC per lattice step
    dsy: float  # stigmator Y DAC per lattice step
    mag: float | None  # nominal magnification, None when not recorded
    date: str = ""  # acquisition date (one microscope session)

    @property
    def h(self) -> int:
        return self.grid // 2


def manifest() -> dict[str, VolumeMeta]:
    out: dict[str, VolumeMeta] = {}
    with (DATA / "volumes.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["volume_id"]] = VolumeMeta(
                vid=row["volume_id"],
                grid=int(row["grid_size"]),
                dz=float(row["step_dz_dac"]),
                dsx=float(row["step_dsx_dac"]),
                dsy=float(row["step_dsy_dac"]),
                mag=float(row["magnification_x"]) if row["magnification_x"] else None,
                date=row["acquired_date"],
            )
    return out


def folds() -> list[dict]:
    """The benchmark's 5 folds: each has ``fold``, ``train`` (32 volume ids) and ``val`` (8 held-out ids)."""
    return sorted(json.loads(FOLDS.read_text(encoding="utf-8"))["folds"], key=lambda f: int(f["fold"]))


def cache_path(vid: str) -> Path:
    return CACHE / f"{vid}.npy"


def build_volume(meta: VolumeMeta) -> np.ndarray:
    import cv2

    n, h = meta.grid, meta.h
    cube: np.ndarray | None = None
    seen = 0
    with (DATA / meta.vid / "dataset_labels.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            img = cv2.imread(str(DATA / meta.vid / row["filename"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"{meta.vid}/{row['filename']}")
            if cube is None:
                cube = np.zeros((n, n, n) + img.shape, np.uint8)
            cube[int(row["iz"]) + h, int(row["ix"]) + h, int(row["iy"]) + h] = img
            seen += 1
    if cube is None or seen != n**3:
        raise ValueError(f"{meta.vid}: expected {n**3} images, found {seen}")
    return cube


def load_volume(vid: str, mmap: bool = False) -> np.ndarray:
    """uint8 array of shape ``(n, n, n, H, W)``; build the cache with ``python -m solver.data`` first."""
    return np.load(cache_path(vid), mmap_mode="r" if mmap else None)


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    metas = manifest()
    for vid, meta in metas.items():
        path = cache_path(vid)
        if path.is_file():
            continue
        np.save(path, build_volume(meta))
        print(f"cached {vid} ({meta.grid}^3)", flush=True)
    total = sum(cache_path(v).stat().st_size for v in metas) / 1e9
    print(f"{len(metas)} volumes cached under {CACHE} ({total:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
