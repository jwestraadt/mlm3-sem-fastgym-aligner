# SEM-FASTGym aligner: jump, then verify

A solution to challenge 3.25, *Fast and Robust Autofocus-Autostigmation Adjustment on SEM*, of the
[ML in Microscopy Hackathon 3](https://github.com/christophys/MLM3_Challenges). The task, on the
[SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) benchmark: start at a random focus and stigmator setting, take as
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

## How to run it (for the judges)

It needs Python 3.11 or newer, the SEM-FASTGym repository and its dataset.

> **Tested.** On Windows 11, in a new, empty Python 3.11 environment with `requirements.txt` installed (PyTorch 2.16,
> CPU), all 14 tests passed and the self-check passed: the aligner ended 36 of 36 episodes exactly as SEM-FASTGym's own
> evaluator did, at 10 and at 50 images, for the PyTorch, TorchScript and ONNX models. SEM-FASTGym and the dataset
> came from an existing local copy through the `SEM_FASTGYM` variable (step 1, second option); the fresh clone and
> download in the first option were not re-run for this test.

### 1. Install (once)

```sh
git clone https://github.com/jwestraadt/mlm3-sem-fastgym-aligner
cd mlm3-sem-fastgym-aligner
pip install -r requirements.txt

git clone https://github.com/zzy-kevin/SEM-FASTGym            # the solver looks for it here
pip install -e SEM-FASTGym --no-deps
cd SEM-FASTGym && python scripts/download_dataset.py && cd ..   # into SEM-FASTGym/data/sem_fastgym_v1
```

If you already have SEM-FASTGym and its dataset, skip the clone and download and point to them:

```sh
pip install -e /path/to/SEM-FASTGym --no-deps
export SEM_FASTGYM=/path/to/SEM-FASTGym                 # PowerShell: $env:SEM_FASTGYM = "C:\path\to\SEM-FASTGym"
export SEM_FASTGYM_DATA=/path/to/sem_fastgym_v1         # only if the dataset is not under SEM-FASTGym/data
```

### 2. Check it

```sh
python -m solver.aligner --self-check     # about 1 minute
python -m pytest solver/tests -q
```

The self-check compares the exported networks with the PyTorch one on real image pairs, then runs the aligner through
its microscope interface on the simulator and compares every episode with SEM-FASTGym's `evaluate_controller`.

### 3. Run it on the benchmark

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
without the test volumes (step 5).

### 4. Run it on a microscope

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

### 5. Retrain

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
- **SEM-FASTGym and its dataset.** Both are the work of their authors and are fetched in step 1.

To rebuild the PDF from `solver/` (needs pandoc and XeLaTeX):

```sh
pandoc REPORT.md -o REPORT.pdf --columns=400 --pdf-engine=xelatex -V mainfont="Cambria" -V monofont="Consolas" -V mathfont="Cambria Math"
```

## Credits

- **SEM-FASTGym**, by Kevin Zhang, Magnus Ma, Luke Menezes, Yutong Liu, Yin Zhu, Masha Stanko, Zhi Yi Wang, Dian Yu,
  Jane Howe and Jason Hattrick-Simpers (University of Toronto): the
  [dataset](https://doi.org/10.5281/zenodo.25042491) (CC BY 4.0), the simulator, the benchmark, the baselines and the
  RL agent ([repository](https://github.com/zzy-kevin/SEM-FASTGym), MIT). The network here was trained on their data
  and every number here was measured with their benchmark.
- **The verify-stage sharpness score** is ported from another team's solution to this challenge,
  [iamkucuk/mic3-fast-sem-autofocus](https://github.com/iamkucuk/mic3-fast-sem-autofocus) (MIT). Their licence notice
  is kept in `solver/st_score.py`. Their own controller reports higher accuracy than this one at 25 and 50 images.
- **DeepFocus** (Schubert, Saxena and Kornfeld, *Nature Communications* 2024,
  [arXiv:2305.04977](https://arxiv.org/abs/2305.04977)) introduced reading focus and astigmatism from two images with
  a CNN, the idea behind the jump stage. No DeepFocus code or weights are used. Their paper notes a patent
  application on the method (EP21212051).
- **The hackathon organisers**, for the challenge.
- Written with the support of Claude, Anthropic's AI model.

## Licence

MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
