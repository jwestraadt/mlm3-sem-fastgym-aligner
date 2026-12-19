# SEM-FASTGym aligner: jump, then verify

A solution to challenge 3.25, *Fast and Robust Autofocus-Autostigmation Adjustment on SEM*, of the ML in Microscopy
Hackathon 3. **I did this out of interest after the event. It is not a submission to the competition.** The challenge, its dataset and its benchmark,
[SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym), come from the group of Jason Hattrick-Simpers and Jane Howe at
the University of Toronto. The task: start at a random focus and stigmator setting, take as
few images as possible, and stop exactly on the expert's optimum, on specimens the controller has not seen.

The controller works in two stages. A small neural network reads two images one focus step apart and **jumps** close to
the optimum. A sharpness comparison with the neighbouring settings then **verifies** the exact point and decides when
to stop.

**Read the report first:** [solver/REPORT.pdf](solver/REPORT.pdf) (two pages) has the results, the method, the
limitations and the credits.

## Result

Exact success on held-out data, from every lattice start (25,346 episodes per row).

| Controller | Within 10 images | Within 15 | Within 50 | Mean images |
|:---|---:|---:|---:|---:|
| **This work, new specimens** (5-fold cross-validation) | **75.4 %** | **87.9 %** | **92.7 %** | 14.8 |
| **This work, new acquisition days** (whole day held out) | 50.4 % | 78.7 % | 89.6 % | 17.9 |
| SEM-FASTGym RL agent | 1.8 % | 19.1 % | 77.1 % | 23.1 |
| Best classical baseline (quadratic line search) | 0.2 % | 0.2 % | 78.6 % | 28.4 |

![Exact success against the image budget](solver/report/figs/success_vs_budget.png)

These are results on recorded images from one microscope. The method has not been run on a live instrument.

## How the other methods do here

SEM-FASTGym ships 12 baselines and its own RL agent. I ran all of them under the benchmark's protocol (same five
folds, every lattice start, 25,346 episodes each, 50-image cap), with the repository's default settings and no tuning
of my own. A run ends in one of four ways: **success** (stopped exactly on the optimum), **wrong stop** (stopped
somewhere else), **out of images** (never stopped), or **left the range** (asked for a setting outside the allowed
area).

| Method | Kind | Success | Mean images | Wrong stop | Out of images | Left the range |
|:---|:---|---:|---:|---:|---:|---:|
| **This work** | network jump + sharpness verify | **92.7 %** | 14.8 | 5.5 % | 0 % | 1.8 % |
| Quadratic line search | sharpness search | 78.6 % | 28.4 | 17.4 % | 1.7 % | 2.3 % |
| RL agent (SEM-FASTGym's) | reinforcement learning | 77.1 % | 23.1 | | | |
| Hill climb | sharpness search | 70.5 % | 38.1 | 19.6 % | 9.1 % | 0.8 % |
| Imitation learning, augmented | learned policy (DAgger) | 44.5 % | 11.7 | 53.0 % | 1.4 % | 1.1 % |
| Imitation learning | learned policy (DAgger) | 43.3 % | 15.9 | 47.2 % | 6.9 % | 2.6 % |
| Coordinate sweep | sharpness search | 31.7 % | 30.0 | 68.0 % | 0 % | 0.4 % |
| Nelder-Mead | sharpness search | 31.6 % | 28.2 | 45.6 % | 2.7 % | 20.1 % |
| BEACON | Bayesian optimisation | 23.2 % | 23.8 | 22.8 % | 0 % | 54.0 % |
| Ong 1997 | FFT rule | 16.6 % | 38.1 | 15.8 % | 67.0 % | 0.6 % |
| GP regression | Bayesian optimisation | 12.8 % | 10.2 | 75.8 % | 0 % | 11.4 % |
| Random sampling | reference | 7.4 % | 50.0 | 92.6 % | 0 % | 0 % |
| MAPFoSt | physics model, image pair | 5.2 % | 8.5 | 89.7 % | 0 % | 5.1 % |
| DeepFocus-style pair CNN | network, image pair | 1.2 % | 5.2 | 84.6 % | 0 % | 14.2 % |
| Stop at start | reference | 0.2 % | 1.0 | 99.8 % | 0 % | 0 % |

The outcome breakdown for the RL agent was not tabulated. The row for this work is the held-out 5-fold result.

How each group fails, as far as the numbers show:

- **Sharpness searches** (quadratic line search, hill climb, coordinate sweep, Nelder-Mead) are slow. They need 28 to
  38 images, and within 15 images none of them exceeds 0.2 %. When they do stop in the wrong place it is usually on a
  false sharpness peak. Nelder-Mead also walks out of the range in a fifth of its runs.
- **Bayesian optimisation** (BEACON, GP regression) explores too widely for a small lattice. BEACON leaves the allowed
  range in 54 % of runs, and GP regression stops early in the wrong place in 76 %.
- **Ong 1997** rarely decides to stop: 67 % of its runs use all 50 images without stopping.
- **Imitation learning** is quick, about 12 to 16 images, but stops off the optimum in about half of its runs.
- **MAPFoSt** stops after about 8 images, and 90 % of those stops are not on the optimum. It fits a physical model of
  the probe to an image pair, and that model has to match the instrument; here it is used as the repository
  configures it, without a calibration of my own.
- **The DeepFocus-style network** stops after about 5 images and is almost never on the optimum. On held-out volumes
  its reading is off by about 2 lattice steps on average, barely better than always answering "you are already there"
  (2.06 steps), so it fits its training specimens but does not carry over to new ones. Two cautions: this is
  SEM-FASTGym's re-implementation, trained here for 300,000 steps per fold where the default is 1,000,000 (its held-out
  error had stopped improving), and it is not the original DeepFocus, which was built for another microscope and
  judged by a tolerance around the optimum, not by landing on an exact lattice point.

The common thread: the benchmark counts only an exact stop. Methods that estimate the optimum from one or two images
get near it and stop one or more steps away, and methods that search by sharpness get there but spend many images.
That reading is mine; the table is what was measured.

## Contents

| Path | What it is |
|:---|:---|
| `solver/aligner.py` | The aligner: runs the controller through a small microscope interface, plus `--self-check` |
| `solver/jv2_controller.py`, `solver/jv_controller.py`, `solver/controller.py` | The controller: jump, guard, verify, budget handling |
| `solver/pairnet.py` | The pair network (log power spectra of two images into a small CNN) |
| `solver/st_score.py` | The verify-stage sharpness score (ported, MIT; see Credits) |
| `solver/model/` | Final network (PyTorch, TorchScript, ONNX) and the controller's settings (`config.json`) |
| `solver/train_pairnet.py`, `solver/export_pairnet.py`, `solver/data.py` | Training, export and data access |
| `solver/tests/` | Tests |
| `solver/REPORT.pdf`, `solver/REPORT.md` | The report and its source |
| `solver/report/` | The script that draws the report's figure, and the figure |

## The dataset

Everything here was trained and measured on the **SEM-FASTGym Dataset V1.0** (Kevin Zhang, Jane Howe and Jason
Hattrick-Simpers, University of Toronto):

- **Where:** Zenodo, [doi:10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491)
  (file `SEM-FASTGym_v1.0.zip`, about 2.7 GB; licence CC BY 4.0).
- **What:** 25,346 real SEM micrographs (8-bit, 388 x 388 pixels) in 40 volumes from 10 specimens, recorded on a
  Hitachi SU7000 at the Open Centre for the Characterization of Advanced Materials (OCCAM), University of Toronto.
  Each volume is a cubic lattice of focus, stigmator X and stigmator Y settings around an expert-tuned optimum:
  13 volumes of 7 x 7 x 7, 25 of 9 x 9 x 9 and 2 of 11 x 11 x 11.
- **Code that reads it:** [github.com/zzy-kevin/SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) (simulator,
  benchmark and baselines, MIT). Its `scripts/download_dataset.py` downloads and extracts the dataset for you.

The dataset is not included in this repository. If you use it, cite its authors:

```bibtex
@misc{zhang2026semfastgym,
  author       = {Zhang, Kevin and Ma, Magnus and Menezes, Luke and Liu, Yutong and Zhu, Yin and Stanko, Masha and Wang, Zhi Yi and Yu, Dian and Howe, Jane and Hattrick-Simpers, Jason},
  title        = {{SEM-FASTGym}: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25042491},
  url          = {https://doi.org/10.5281/zenodo.25042491}
}
```

## Installation

### What you need

- **Python 3.11 or newer** and **git**.
- **About 4 GB of free disk space** for the dataset and the Python packages (about 8 GB if you also retrain).
- **No GPU** for running and checking the aligner. A CUDA GPU is recommended only for retraining the network.

### Windows, macOS and Linux

| System | Status |
|:---|:---|
| **Windows 10/11** | Tested (Windows 11, Python 3.11, PyTorch 2.16 on CPU, and on an NVIDIA GPU during development) |
| **Linux** | Expected to work, not tested. The code is plain Python and every dependency publishes Linux packages |
| **macOS** (Intel and Apple silicon) | Expected to work, not tested. Retraining would run on the CPU and be slow, because the training script uses a GPU only through CUDA |

Paths are handled with `pathlib`, and there is no Windows-only code. If something fails on Linux or macOS, please open
an issue.

### Steps

1. **Get the code and make an environment.**

   Linux and macOS:

   ```sh
   git clone https://github.com/jwestraadt/mlm3-sem-fastgym-aligner
   cd mlm3-sem-fastgym-aligner
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Windows (PowerShell):

   ```powershell
   git clone https://github.com/jwestraadt/mlm3-sem-fastgym-aligner
   cd mlm3-sem-fastgym-aligner
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install the Python packages** (same on every system):

   ```sh
   pip install -r requirements.txt
   ```

   This installs NumPy, SciPy, OpenCV, Gymnasium, Matplotlib, PyTorch, ONNX Runtime and pytest. For a GPU build of
   PyTorch, follow [pytorch.org/get-started](https://pytorch.org/get-started/locally/) first.

3. **Get SEM-FASTGym and the dataset** (same on every system; run from this repository's folder):

   ```sh
   git clone https://github.com/zzy-kevin/SEM-FASTGym
   pip install -e SEM-FASTGym --no-deps
   python SEM-FASTGym/scripts/download_dataset.py
   ```

   The last command downloads about 2.7 GB from Zenodo into `SEM-FASTGym/data/sem_fastgym_v1`. If you downloaded the
   zip yourself, use `python SEM-FASTGym/scripts/download_dataset.py --local-zip /path/to/SEM-FASTGym_v1.0.zip`.

4. **Already have SEM-FASTGym or the dataset somewhere else?** Skip the clone or the download and set one or both of
   these instead:

   ```sh
   pip install -e /path/to/SEM-FASTGym --no-deps
   export SEM_FASTGYM=/path/to/SEM-FASTGym              # PowerShell: $env:SEM_FASTGYM = "C:\path\to\SEM-FASTGym"
   export SEM_FASTGYM_DATA=/path/to/sem_fastgym_v1      # only if the dataset is not under SEM-FASTGym/data
   ```

**What was tested:** on Windows 11, in a new, empty Python 3.11 environment with steps 1, 2 and 4, all 14 tests and
the self-check below passed. The clone and download in step 3 use SEM-FASTGym's own script and were not re-run for
this test.

## Using it

### 1. Check the installation

```sh
python -m solver.aligner --self-check     # about 1 minute
python -m pytest solver/tests -q
```

The self-check compares the exported networks with the PyTorch one on real image pairs, then runs the aligner through
its microscope interface on the simulator and compares every episode with SEM-FASTGym's `evaluate_controller`.

### 2. Run it on the benchmark

```python
from sem_fastgym import evaluate_controller
from solver.aligner import FINAL, load_final_config
from solver.data import DATA
from solver.jv2_controller import JV2Controller
from solver.jv_controller import ImageReader

controller = JV2Controller(ImageReader(FINAL / "pairnet" / "model.pt"), load_final_config())
s = evaluate_controller(controller, DATA, fold=0, max_steps=15, max_starts_per_volume=32, seed=0)
print(s["exact_success"], s["mean_steps"])
```

`max_steps` is the image budget; the controller plans around it. Note that the released network was trained on all
40 volumes, so this run scores it on images it has seen. The held-out numbers in the table came from networks trained
without the test volumes (see *Retrain the network*).

### 3. Run it on a microscope

Give the aligner an object with four methods and a function that grabs an image, the same interface as SEM-FASTGym's
`scripts/afas_rl_v2.py`:

```python
from solver.aligner import AlignSettings, Aligner

aligner = Aligner.from_final(backend="onnx")        # or "torch", "torchscript"
result = aligner.run(sem, grab_image_fn, AlignSettings(step=(20.0, 60.0, 60.0), max_images=20))
print(result.status, result.final_setting, result.images)
```

`sem` implements `get_focus() -> (coarse, fine)`, `set_focus_safe(coarse, fine)`, `get_stigmation() -> (x, y)` and
`set_stigmation(x, y)`. `step` is the size of one move in instrument units for focus, stigmator X and stigmator Y.
Optional limits (`focus_range`, `stig_x_range`, `stig_y_range`, `max_offset`) are never exceeded. This path is tested
on the simulator and on a synthetic microscope only. On a real instrument the step sizes and stigmator axes must be
calibrated and the network fine-tuned first; see the report's limitations.

### 4. Retrain the network

```sh
python -m solver.data                                              # once: cache the volumes as arrays (about 3.8 GB)
python -m solver.train_pairnet --fold 0                            # one benchmark fold held out
python -m solver.train_pairnet --holdout-dates 2026-10-08          # a whole acquisition day held out
python -m solver.train_pairnet --all-volumes --out-dir runs/final  # the released network's recipe
python -m solver.export_pairnet --model runs/final/model.pt --out runs/final
```

One training takes about 20 minutes on a single GPU.

## What is not here

- **The per-fold and per-day networks** behind the held-out numbers, and the scripts that tuned the controller's
  settings on training volumes and produced the tables in the report. They are development code with large intermediate
  files; the settings they chose are in `solver/model/config.json`.
- **SEM-FASTGym and its dataset.** Both are the work of their authors; see *The dataset* and *Installation*.

To rebuild the PDF from `solver/` (needs pandoc and XeLaTeX):

```sh
pandoc REPORT.md -o REPORT.pdf --columns=400 --pdf-engine=xelatex -V mainfont="Cambria" -V monofont="Consolas" -V mathfont="Cambria Math"
```

## Credits

- **SEM-FASTGym**, by Kevin Zhang, Magnus Ma, Luke Menezes, Yutong Liu, Yin Zhu, Masha Stanko, Zhi Yi Wang, Dian Yu,
  Jane Howe and Jason Hattrick-Simpers (Department of Materials Science and Engineering, University of Toronto): the
  challenge itself, the
  [dataset](https://doi.org/10.5281/zenodo.25042491) (CC BY 4.0), the simulator, the benchmark, the baselines and the
  RL agent ([repository](https://github.com/zzy-kevin/SEM-FASTGym), MIT). The network here was trained on their data
  and every number here was measured with their benchmark.
- **The verify-stage sharpness score** is ported from another team's solution to this challenge,
  [iamkucuk/mic3-fast-sem-autofocus](https://github.com/iamkucuk/mic3-fast-sem-autofocus) (MIT). Their licence notice
  is kept in `solver/st_score.py`. Their own controller reports higher accuracy than this one at 25 and 50 images.
  I took the idea of this score from their submission. The score is not novel in itself (it is the smallest
  eigenvalue of the image's structure tensor, a standard sharpness measure, and SEM-FASTGym already ships a
  single-scale version of it), but using it at three scales helped this solution.
- **DeepFocus** (Schubert, Saxena and Kornfeld, *Nature Communications* 2024,
  [arXiv:2305.04977](https://arxiv.org/abs/2305.04977)) introduced reading focus and astigmatism from two images with
  a CNN, the idea behind the jump stage. No DeepFocus code or weights are used. Their paper notes a patent
  application on the method (EP21212051).
- **The organisers of the ML in Microscopy Hackathon 3**, for hosting the event.
- Written with the support of Claude, Anthropic's AI model.

## Licence

MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
