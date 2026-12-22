---
venue: IROS
year: 2023
repo: SeasonDepth__SeasonDepth
url: https://github.com/SeasonDepth/SeasonDepth
commit: 576e9f2
paper: "SeasonDepth: Cross-Season Monocular Depth Prediction Dataset and Benchmark Under Multiple Environments"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/predict.py, docker/run_demo.py
base_image: python:3.10-slim-bookworm (+ PyTorch 2.1.2 cu118)
gpu_required: optional
data: "downloaded SeasonDepth validation set from figshare 14731323 (10.8 GB, all 17,225 images); demo fetches every 50th image (345) by HTTP range requests; weights of Monodepth2, MegaDepth, PackNet-SfM, BTS from their authors (0.74 GB)"
demo: Runs KITTI-pretrained depth networks (inference only) on SeasonDepth validation images, scores them with the unmodified eval_code/evaluation.py and compares with Table 3 of the paper
run_command: docker build -t osrr/seasondepth__seasondepth:demo . && docker run --rm --gpus all osrr/seasondepth__seasondepth:demo
result: partial
result_detail: "Full validation set (17,225 images), KITTI-pretrained weights, unmodified evaluator: Monodepth2 AbsRel 0.2553 / a1 0.6248 (paper Table 3: 0.256 / 0.624) and BTS 0.6675 / 0.2117 (0.676 / 0.209), variance and range also match; MegaDepth 0.332 / 0.511 (0.515 / 0.417) and PackNet 0.270 / 0.605 (0.722 / 0.421) differ; 2 of 4 models pass, criterion needed 3; demo (345 images, Monodepth2) PASS"
fixes: PyTorch index as only index fails (flit_core for typing-extensions) -> PyPI main index + --extra-index-url; PackNet checkpoint holds a yacs config -> yacs installed, full torch.load after sha256 check; BTS loader asks for ImageNet weights -> constructor stubbed (weights come from the checkpoint); figshare archive grouped by environment not slice -> one folder "all"; --disp2depth unusable with PNG predictions -> depth converted before saving
image_size: 5.1 GB
build_minutes: 6
work_minutes: 140
date: "2026-12-21"
---

## Summary

The repository is the evaluation toolkit of the SeasonDepth benchmark: one script,
`eval_code/evaluation.py`, that aligns each predicted depth map to the ground truth by mean and
variance and reports AbsRel and a1 averaged over images, their variance across the 12 environments
and their relative range. The paper's Table 3 (also `figure/results_val.png`) lists those numbers
for KITTI-pretrained networks evaluated without fine-tuning on the validation set (17,225 images).

I ran four of those networks with their authors' released weights (inference only) on the full
validation set, fed the predictions to the unmodified evaluator, and compared with Table 3.
**Monodepth2 and BTS reproduce Table 3 almost to the last digit** (all six metrics; BTS AbsRel 0.6675 vs 0.676). **MegaDepth and
PackNet do not**: both come out much better than the paper says (AbsRel 0.332 vs 0.515 and 0.270 vs
0.722), and none of the input/output variants I tried reproduces the paper's values. By the
criterion written before the first evaluation (3 of 4 models needed), the result is `partial`.

The demo (default `docker run`) fetches every 50th validation image (345 images, about 220 MB) by HTTP
range requests into the figshare archive, runs Monodepth2 and prints `[demo] RESULT: PASS`.

## Repository

- `eval_code/evaluation.py` (323 lines): `--pred_pth`, `--gt_pth`, `--results_pth`, `--disp2depth`,
  `--gui`. Environment from characters 13-17 of the file name (`digit_list`, line 18), camera from
  character 11. Writes xls files and prints six numbers.
- `dataset_info/README.md`, `tutorial/README.md`: dataset layout, licence (CC BY-NC-SA 4.0), how to
  fine-tune BTS / SfMLearner for the challenge (training: not run).
- No network code, no predictions, no data in the repository.
- Paper: arXiv 2011.04408v7 (17 Jul 2023), Table 3 (cross-dataset, validation set), Tables 9/10
  (per environment), Appendix B.1 (which code and weights were used for each network).

## Steps

1. **Paper and target.** Read the arXiv PDF (`pdftotext`). Target: Table 3, rows Monodepth2,
   MegaDepth, BTS, PackNet: the four networks with weights downloadable without registration
   (Google Drive-only weights such as SGDepth, SfMLearner, FSRE, CADepth, VADepth were not tried).
   Variants from Appendix B.1: Monodepth2 mono+stereo 640x192; BTS DenseNet161 Eigen split
   (I first picked ResNeXt101 by mistake and corrected it before any network ran); PackNet ResNet18
   ImageNet+KITTI 640x192 (`ResNet18_MR_selfsup_K`); MegaDepth "pre-trained models as described in
   the paper" (`best_generalization_net_G.pth`, the model of the MegaDepth demo).
2. **Pass criterion, written before the first evaluation**:
   per model, average AbsRel within ±10 % of Table 3 and average a1 within ±0.05; demo PASS =
   Monodepth2 passes; `success` = Monodepth2 passes, at least 3 of 4 models pass and the AbsRel
   ranking equals the paper's; otherwise `partial`. Variance and relative range reported only.
3. **Data.** figshare 14731323 has one file, `SeasonDepth_testset.zip` (10.8 GB, md5
   `a718ff392c5cd68d829181bb1d8402ed`, checked). It holds `depth.zip` and `RGB.zip` **stored
   uncompressed**, so single images can be read by HTTP range requests; the demo uses that. Inside,
   images are grouped `env*/c*/`, not by slice as the README shows, so all images go into one
   folder `all` (the evaluator gets the environment from the file name, so slices do not matter for
   the totals). 17,225 images with depth, the paper's count. The seasondepth-challenge.org test-set
   link in the README returns 404. The Extended CMU Seasons slices (7-9 GB each) were not needed.
4. **Image.** `python:3.10-slim`, PyTorch 2.1.2+cu118, numpy 1.26.4, OpenCV 4.9, xlwt/xlrd; the four
   network repositories cloned at pinned commits into `/opt/models`. First build failed:
   `ERROR: No matching distribution found for flit_core<4,>=3.11` (with `--index-url` of PyTorch,
   pip cannot build the typing-extensions sdist) -> PyPI main index plus `--extra-index-url`.
   PackNet checkpoint: `Unsupported class yacs.config.CfgNode` with `weights_only=True` -> yacs
   installed, full load after the sha256 check of the file. Non-root `USER demo`.
5. **Inference** (`docker/predict.py`), preprocessing as in each author's demo/test script:
   Monodepth2 LANCZOS resize to 640x192, `disp_to_depth(0.1, 100)` depth; PackNet same, depth = 1/inv
   depth; MegaDepth 512x384 bilinear, depth = exp(output); BTS full 1024x768 (the KITTI crop does not
   fit), ImageNet normalisation, focal 715.0873 so the focal factor is 1 (paper: focal does not
   matter). Predictions saved as 16-bit PNG at the network's output size, each scaled to the full
   16-bit range (the evaluator's mean/variance alignment makes the scale irrelevant; it resizes to
   1024x768 itself).
6. **Smoke run** on every 50th image (345): Monodepth2 0.2516/0.6305,
   BTS 0.6655/0.2115 (close to the paper), MegaDepth 0.334/0.512, PackNet 0.2695/0.6028 (far).
7. **Full run**, all 17,225 images, four networks (GPU RTX 3090, peak about 6 GB;
   inference 178 s Monodepth2, 726 s MegaDepth, 204 s PackNet, 1408 s BTS; each evaluator
   pass about 12 min on one CPU core).
8. **Diagnostics for MegaDepth and PackNet** (every second image of the 345, 173 images; not part of the
   criterion). Tried: BGR input, full-resolution input, log depth, linear 1-disparity, and three
   ways the paper may have saved predictions (8-bit inverse depth inverted, 8-bit depth, KITTI-style
   depth*256 wrapping in uint16). None reproduces the paper: PackNet 0.263-0.404 AbsRel (full-resolution input gives 0.680 but a1 0.236, not 0.421), MegaDepth 0.336-0.587 with a1 never near 0.417 at the same time; the 8-bit and wrapping variants change nothing. The other MegaDepth weights (`best_vanila_net_G.pth`) give 0.350 / 0.489, and 0.514 / 0.359 with full-resolution input (AbsRel as in the paper, a1 not).
   Added on 2026-12-22: the MegaDepth site also offers four models "as described in our paper"
   (`test_model_1_4.zip`; one of them, `best_model_2_net_G.pth`, is the same file as `best_vanila_net_G.pth`), wording close to Appendix B.1. On the same
   173 images they give, at 512x384, AbsRel 0.346-0.370 and a1 0.465-0.489 (mean of the four
   0.354 / 0.481), and at 1024x768 AbsRel 0.514-0.573 and a1 0.328-0.359 (mean 0.551 / 0.336).
   They do not reproduce 0.515 / 0.417 either. The full run used `best_generalization_net_G.pth`.
9. **Evaluator check of `--disp2depth`**: with PNG disparity, `pred_depth[pred_depth > 0] = 1 /
   pred_depth[...]` (evaluation.py:101) writes floats below 1 back into the uint16 array, i.e. 0;
   all pixels then become 1, `pred_var` is 0 and the run prints AbsRel 0.9999, a1 0.0000. Predictions must therefore be saved as depth, which is what `predict.py` does.

## Result

Full validation set (17,225 images), unmodified `evaluation.py`:

| Model (weights) | Source | AbsRel avg | a1 avg | AbsRel var (1e-2) | a1 var (1e-2) | AbsRel rel. range | 1-a1 rel. range | Criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Monodepth2 (mono+stereo 640x192) | paper Table 3 | 0.256 | 0.624 | 0.0311 | 0.0532 | 0.235 | 0.229 | |
| | ours | 0.2553 | 0.6248 | 0.0310 | 0.0533 | 0.2346 | 0.2292 | pass |
| BTS (DenseNet161, Eigen) | paper Table 3 | 0.676 | 0.209 | 0.545 | 0.0650 | 0.405 | 0.129 | |
| | ours | 0.6675 | 0.2117 | 0.5391 | 0.0657 | 0.4055 | 0.1306 | pass |
| MegaDepth (best_generalization) | paper Table 3 | 0.515 | 0.417 | 0.0874 | 0.0285 | 0.200 | 0.107 | |
| | ours | 0.3324 | 0.5114 | 0.0658 | 0.0469 | 0.238 | 0.1387 | fail |
| PackNet (ResNet18 MR selfsup K) | paper Table 3 | 0.722 | 0.421 | 0.187 | 0.0705 | 0.186 | 0.155 | |
| | ours | 0.2700 | 0.6049 | 0.0424 | 0.0685 | 0.2283 | 0.2159 | fail |

```
[demo] 17225 of 17225 validation images; paper = Table 3 (all images)
[demo] model                   AbsRel      a1   var e-2   var e-2     rng     rng
[demo] monodepth2 paper         0.256   0.624    0.0311    0.0532   0.235   0.229
[demo] monodepth2 depth        0.2553  0.6248     0.031    0.0533  0.2346  0.2292  ok
[demo] megadepth paper          0.515   0.417    0.0874    0.0285     0.2   0.107
[demo] megadepth depth         0.3324  0.5114    0.0658    0.0469   0.238  0.1387  differs
[demo] packnet paper            0.722   0.421     0.187    0.0705   0.186   0.155
[demo] packnet depth             0.27  0.6049    0.0424    0.0685  0.2283  0.2159  differs
[demo] bts paper                0.676   0.209     0.545     0.065   0.405   0.129
[demo] bts depth               0.6675  0.2117    0.5391    0.0657  0.4055  0.1306  ok
[demo] RESULT: PASS (monodepth2; 2/4 models within AbsRel 10 % and a1 0.05)
```

Ranking by AbsRel: paper Monodepth2 < MegaDepth < BTS < PackNet; ours Monodepth2 < PackNet < MegaDepth < BTS (differs).

Demo (default `docker run`, 345 images):

```
[demo] 345 of 17225 validation images; paper = Table 3 (all images)
[demo] model                   AbsRel      a1   var e-2   var e-2     rng     rng
[demo] monodepth2 paper         0.256   0.624    0.0311    0.0532   0.235   0.229
[demo] monodepth2 depth        0.2516  0.6305    0.0819    0.2459   0.428  0.4699  ok
[demo] RESULT: PASS (monodepth2; 1/1 models within AbsRel 10 % and a1 0.05)
```

(The variance and range on 345 images are noisier than on the full set; the averages match.) A second run of the plain default command, with no data mounted, fetched the subset again from figshare and printed the same numbers.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/SeasonDepth__SeasonDepth.git
cd SeasonDepth__SeasonDepth
docker build -t osrr/seasondepth__seasondepth:demo .
# demo: Monodepth2 on every 50th validation image (downloads ~320 MB)
docker run --rm --gpus all osrr/seasondepth__seasondepth:demo
# full validation set, four networks (download the 10.8 GB archive from figshare 14731323 to <dl>)
mkdir -p <data> && chmod a+w <data>
docker run --rm --gpus all -v <data>:/data -v <dl>:/dl:ro -e DATA_DIR=/data \
  osrr/seasondepth__seasondepth:demo python docker/run_demo.py --every 1 \
  --archive /dl/SeasonDepth_testset.zip --models monodepth2 megadepth packnet bts
```

Without `--archive` the full set is read from figshare by range requests (slower). Without a GPU,
leave out `--gpus all` (CPU path works; BTS is slow on CPU).

## Limitations / notes

- Only 4 of the 18 networks of Table 3 were run; the others need Google Drive / cloudstor weights or
  other frameworks (TensorFlow for monoResMatch). Table 2 (test set, fine-tuned models) and Tables
  4/5 need training: not run.
- MegaDepth and PackNet come out far better than the paper. The cause may be
  in the exact weights, the input size or how the predictions were saved. Not confirmed; none of the variants tried reproduces 0.515 / 0.722.
- For two networks the per-environment Tables 9/10 do not average to Table 3: Monodepth2 (0.420 /
  0.429, Table 3 0.256 / 0.624) and SfMLearner (0.693 / 0.265, Table 3 0.360 / 0.495). Our Monodepth2
  run matches Table 3, also in variance and range, which are computed from the per-environment means.
  For the other 13 networks of Tables 9/10, including BTS, MegaDepth and PackNet, the means agree.
- Evaluator caveats (upstream code, not changed): `--disp2depth` fails on integer PNGs (step 9);
  `EMPTY_DICT` is shared by `total_dict`, `slice_dict` and `env_dict` (evaluation.py:245, 257, 266), so
  every value is appended three times and per-slice sheets after the first are cumulative (totals
  unaffected); the average is over images, not over environments; with only some environments
  present the variance and range become NaN.
- Images are CC BY-NC-SA 4.0; weights keep their authors' licences. No account, licence acceptance
  or training was needed.
- Resources: GPU at most about 6 GB. The build has no compile step (pip wheels only).

## Reviewer note (2026-12-22)

- Checked against the output of the full run, the criterion file and the source: the four rows of the table, the pre-set criterion (2 of 4 models pass, 3 needed) and both evaluator bugs (`evaluation.py:101` writes 1/x into an integer array; `EMPTY_DICT` shared at lines 245, 257 and 266) agree with the text.
- The result stays `partial`. The demo's `PASS` covers Monodepth2 only; MegaDepth and PackNet differ from Table 3, and only 4 of its networks were run.
- MegaDepth and PackNet scored better here than in the paper. The cause is not known, so this is reported as a difference, not as an error of the authors.
