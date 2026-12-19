---
title: "Fast autofocus and autostigmation on SEM-FASTGym: jump, then verify"
subtitle: "ML in Microscopy Hackathon 3, challenge 3.25 (Fast and Robust Autofocus-Autostigmation Adjustment on SEM): a study done out of interest after the event, not a competition entry"
author: "Johan Westraadt"
date: "December 2026"
documentclass: article
fontsize: 10pt
geometry: margin=1.3cm
colorlinks: true
header-includes:
  - \renewcommand{\normalsize}{\fontsize{9}{10.8}\selectfont}
  - \setlength{\parskip}{2.5pt}
---

# Summary

**The task.** SEM-FASTGym replays 25,346 real micrographs (40 volumes, 10 specimens, one Hitachi SU7000 at the University of Toronto) recorded on a lattice of focus, stigmator X and stigmator Y settings around an expert-chosen optimum. A controller starts at a random lattice point, asks for images (each one costs a step, the start image included) and must stop *exactly* on the optimum. The challenge asks for few images and for accuracy on specimens the controller has not seen.

**The solution.** Two stages. *Jump:* a small neural network looks at two images one focus step apart and estimates how far the optimum is on all three controls; the controller moves there. This gets close in a few images. *Verify:* a sharpness score is compared between the candidate and its neighbours; the controller moves to any sharper neighbour and stops when the candidate wins. This finds the exact point. A guard stops the occasional bad jump, and the controller plans around the image budget it is given.

**Result.** On held-out specimens the controller reaches the exact optimum in 75 % of runs within 10 images, 88 % within 15 and 93 % within 50 (about 15 images on average). The benchmark's reinforcement-learning agent reaches 2 %, 19 % and 77 % (23 images on average). With a whole acquisition day held out, a stricter test, it reaches 50 %, 79 % and 90 %.

# Results

Exact success (%), every lattice start of every held-out volume (25,346 episodes per row). Baselines are SEM-FASTGym's own implementations, run here under its benchmark protocol with the same five folds.

| Controller | 6 | 8 | 10 | 15 | 25 | 50 images | Mean images |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **This work, new specimens** (5-fold) | **39.9** | **60.4** | **75.4** | **87.9** | **92.2** | **92.7** | 14.8 |
| **This work, new acquisition days** (7 days) | 17.7 | 30.3 | 50.4 | 78.7 | 88.3 | 89.6 | 17.9 |
| Ablation: jump only (network) | 33.2 | 46.4 | 51.0 | 54.0 | 55.2 | 55.3 | 7.4 |
| Ablation: verify only (no network) | | | | | | 88.1 | 21.5 |
| RL agent (SEM-FASTGym) | 0.0 | 0.3 | 1.8 | 19.1 | 63.7 | 77.1 | 23.1 |
| Quadratic line search | 0.0 | 0.0 | 0.2 | 0.2 | 11.2 | 78.6 | 28.4 |
| Hill climb | 0.0 | 0.0 | 0.0 | 0.1 | 6.7 | 70.5 | 38.1 |
| Imitation learning, augmented | 3.0 | 10.3 | 21.2 | 38.2 | 43.5 | 44.5 | 11.7 |
| MAPFoSt | 0.4 | 2.3 | 3.4 | 5.2 | 5.2 | 5.2 | 8.5 |
| DeepFocus-style pair CNN (300k steps) | | | | | | 1.2 | 5.2 |

Each "this work" column is a separate run told that budget; the other rows are one 50-image run, counted as a success within N if it succeeded in at most N images. The other baselines at 50 images: plain imitation learning 43 %, coordinate sweep 32 %, Nelder-Mead 32 %, BEACON 23 %, Ong 1997 17 %, GP regression 13 %. **How they fail:** the sharpness searches need 28 to 38 images; the methods that estimate the optimum from an image pair (MAPFoSt, DeepFocus-style) stop within 5 to 9 images but off the optimum in 85 to 90 % of runs; BEACON leaves the allowed range in 54 % of runs and Ong 1997 runs out of images in 67 %. The README has the full table. The DeepFocus-style baseline was trained for 300,000 steps per fold instead of the default 1,000,000, because its held-out error had stopped improving.

![Exact success against the image budget on held-out data.](report/figs/success_vs_budget.png){width=66%}

**What each part contributes.** The network alone is fast but stops one step off in almost half of the runs. The sharpness walk alone is exact but needs about 21 images. Together they are both fast and exact. **New days are harder for the network.** With an acquisition day held out the network alone drops from 55 % to 35 %, mostly because it misreads the stigmators; the verify stage, which is not trained, is unaffected (88 %) and recovers most of the loss when the budget allows. **Not solved:** on six volumes (14, 16, 17, 21, 24, 32) the sharpest image is not where the expert placed the optimum, and success stays below 90 %.

# Method

1. **Jump (pair network).** Input: two 256 x 256 crops of images one focus step apart. Both are turned into log power spectra, which keep how fine the detail is in each direction and discard where features sit. A small CNN (3.4 M weights) reads the two spectra and their difference and returns the distance to the optimum in focus and both stigmators, in lattice steps. Results from five crops are averaged. The controller moves to the predicted point, takes a new pair and reads again, at most four times. Training: random pairs from the training volumes with random crops, small shifts between the two frames and added noise.
2. **Guard.** With a budget of 15 images or fewer, a jump that lands on a less sharp image ends the jump stage at the sharpest point so far, and after four reads the controller hands over to the verify stage regardless. With larger budgets the second image of each pair is taken on the side already explored. Both rules cut the runs that would otherwise walk out of the allowed range.
3. **Verify (sharpness walk).** The score is the smallest eigenvalue of the image's structure tensor, averaged over three blur scales (the log of it). It measures the sharpness of the *weakest* edge direction, so astigmatism lowers it as well as defocus. The controller compares the candidate with its six neighbours (one step either way in each control), checking first the side the network thinks most likely. It moves to a sharper neighbour, and stops when the candidate beats all neighbours it had to check. Near-ties get up to two extra looks. Every image already taken is reused.
4. **Budget.** The controller knows its image budget. It never takes an image it could not follow with a return, and on its last image it goes to the sharpest point seen.

**How settings were chosen.** All settings (prior widths, guard thresholds, tie margin) were chosen on training volumes only, per fold, with networks that had not seen the held-out volumes. The released model applies the same procedure to all 40 volumes; the numbers above are the held-out estimates of that procedure, not scores of the released model on its own training data.

**The code.** `solver/aligner.py` runs the controller through a small microscope interface (get/set focus, get/set stigmators, grab an image), the same shape as SEM-FASTGym's deployment script. Driven through that interface on the simulator it reproduces the benchmark's episodes exactly (160 of 160 with PyTorch; 159 of 160 with the ONNX export).

# Limitations

- **One instrument, recorded images.** Everything was measured on replayed micrographs from one microscope. There is no drift, no fresh noise per image and no hysteresis. It has not been run on a live microscope.
- **A new microscope needs recalibration.** The network learned this instrument's step sizes and stigmator response; even between days on the same instrument its stigmator reading degrades. Step sizes and stigmator axes must be mapped, and the network fine-tuned on a few small lattices from the new instrument. The verify stage should carry over with little change.
- **Exactness depends on the expert label.** Where the sharpest image and the expert's optimum differ, no sharpness-based stop can be exact.
- **Tight budgets on a new day** remain the weak point (50 % within 10 images).

# Credits

- **SEM-FASTGym** (Kevin Zhang, Magnus Ma, Luke Menezes, Yutong Liu, Yin Zhu, Masha Stanko, Zhi Yi Wang, Dian Yu, Jane Howe, Jason Hattrick-Simpers; Department of Materials Science and Engineering, University of Toronto): the challenge, the dataset ([doi:10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491)), simulator, benchmark protocol, baselines and RL agent ([github.com/zzy-kevin/SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym), MIT). Their paper is in preparation.
- **The verify-stage sharpness score** is ported from another hackathon team's solution, [github.com/iamkucuk/mic3-fast-sem-autofocus](https://github.com/iamkucuk/mic3-fast-sem-autofocus) (MIT, notice kept in `solver/st_score.py`). It replaced SEM-FASTGym's single-scale version of the same measure and added up to 3 points. The idea of this score is theirs. It is not novel in itself (the smallest structure-tensor eigenvalue is a standard sharpness measure), but it helped this solution. Their own controller reports higher accuracy than ours at 25 and 50 images; ours is faster.
- **DeepFocus** (Schubert, Saxena, Kornfeld, *Nature Communications* 2024, [arXiv:2305.04977](https://arxiv.org/abs/2305.04977)) introduced reading focus and astigmatism from two images with a CNN, the idea behind the jump. A patent application on that method is noted in their paper (EP21212051).
- **The organisers of the ML in Microscopy Hackathon 3** for hosting the event. Written with the support of Claude, Anthropic's AI model.
