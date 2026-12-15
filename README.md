# Temporal normalization and quality-gated facial region fusion for camera-based heart rate estimation under dynamic nighttime lighting: a participant-disjoint evaluation

Code accompanying the manuscript of the same title, submitted to **PeerJ Computer Science** (under review).

**Authors**

- Shobana Thippeswamy Sharadha<sup>1,2,*</sup>
- M. Dakshayini<sup>2,3</sup>

<sup>1</sup> Department of Information Science and Engineering, B.M.S. College of Engineering, Bull Temple Road, P.O. Box 1908, Bengaluru 560019, Karnataka, India
<sup>2</sup> Visvesvaraya Technological University, Jnana Sangama, Belagavi 590018, Karnataka, India
<sup>3</sup> Department of Machine Learning (AI and ML), B.M.S. College of Engineering, Bull Temple Road, P.O. Box 1908, Bengaluru 560019, Karnataka, India
<sup>*</sup> Corresponding author

The method in the code is called **QG-RVF** (Quality-Gated Regional–Video Fusion).

---

## 1. Description

This repository contains one Kaggle notebook, `kaggle_dlcn_rppg_human.ipynb`. It estimates heart rate (HR) without contact from facial video, a technique called remote photoplethysmography (rPPG). The notebook is designed for video recorded at night under changing light.

The proposed method is **QG-RVF** (Quality-Gated Regional–Video Fusion). It has two branches that run in parallel on each 10-second window (300 frames):

- **Video branch.** A deep network, PhysNet or PhysFormer, reads the whole face and outputs a pulse waveform.
- **Regional branch.** The face is split into 28 anatomical regions. Each region gets its own pulse, and each region also gets a **label-free quality score q**, a spectral signal-to-noise ratio. A softmax gate, `w = softmax(q / 3 + b)`, gives clean regions a larger weight and noisy regions a smaller one.

The two pulses are combined by residual fusion: `final = video + λ · regional`, with λ learned and starting at 0.1. HR is the spectral peak of the fused pulse.

The notebook covers the full study:
- dataset audit, subject-disjoint 5-fold cross-validation and an 18-arm ablation (90 training jobs);
- classical baselines (GREEN, POS, CHROM, ICA, PBV);
- person-level bootstrap statistics and per-lighting analysis;
- a demo that annotates a video.

**Main result** (96 held-out people, 3,830 matched 10-s windows, person-balanced):

| Method | HR MAE (bpm) [95 % CI] | HR r |
|---|---|---|
| Classical POS | 21.88 [19.99, 23.74] | 0.06 |
| PhysNet (A2) | 1.98 [1.69, 2.28] | 0.85 |
| QG-RVF, PhysNet (Q1) | 1.94 [1.64, 2.24] | 0.86 |
| QG-RVF, PhysFormer (PG) | 1.94 [1.66, 2.25] | 0.88 |
| **Median ensemble QG_MEDIAN** (A2, Q1, P1, PG) | **1.69 [1.45, 1.95]** | **0.90** |

QG_MEDIAN was defined after the first round of analysis, so it is reported as exploratory.

---

## 2. Dataset information

**DLCN** (*Dynamic Lighting Conditions at Night*):

- **Paper:** Z. Li, K. Wang, H. Xiao, X. Liu, F. Zhou, J. Jiang and T. Liu, *Exploring Remote Physiological Signal Measurement under Dynamic Lighting Conditions at Night: Dataset, Experiment, and Analysis*, arXiv:2507.04306, 2025.
- **Source used here:** Kaggle dataset [`dalaoplan/rppg-dlcn`](https://www.kaggle.com/datasets/dalaoplan/rppg-dlcn), version 1.
- **Authors' repository:** https://github.com/dalaoplan/DLCN. The participant consent file `participants_info.xlsx` comes from here.

| Property | Value |
|---|---|
| Files | 780 HDF5 recordings (42.89 GB) |
| Participants | 98 (96 used for cross-validation; pilots P010 and P063 kept out) |
| Recording | about 60 s at 30 fps, 128 × 128 RGB face crops |
| Signals in each `.h5` | `imgs` (video), `bvp` (finger pulse), `hr` (oximeter HR), `spo2` |
| Scenarios | 4 lighting conditions × (at rest, after exercise) = 8 per person |

The four lighting conditions are:
- **FI&FP:** fixed intensity, fixed position
- **VI&FP:** variable intensity, fixed position
- **FI&VP:** fixed intensity, variable position
- **VI&VP:** variable intensity and variable position

**Data notes:**
- One recording (P53_1) has only 167 frames. It cannot form a 300-frame window, so it stays in the audit but is not analysed.
- Oximeter HR and SpO₂ have no timestamps. They are mapped to frames by their position in the recording.
- Respiratory rate (RR) is *derived* from the envelope of the finger pulse. It is not a measured breathing signal.

**Access and terms:** the raw DLCN data is **not** redistributed here. Download it from the sources above and follow the DLCN authors' terms of use. Face images appear in figures only for participants whose consent flag in `participants_info.xlsx` allows academic publication.

---

## 3. Code information

All code is in one notebook, organised as 35 numbered steps. The steps write reusable modules to `OUT_V4/lib/`, which the GPU workers import, and every output goes under `/kaggle/working/human_dog_rppg_study/`.

| Steps | What they do | Main outputs |
|---|---|---|
| 1–2B | Check and install packages; set paths; start a CPU, GPU and RAM monitor; optional private Hugging Face backup | `logs/` |
| 3–7 | Find the dataset; audit file identity, HDF5 structure and labels; label EDA | audit tables and plots |
| 8–9 | Person-disjoint 5-fold split; index complete 300-frame windows | split CSVs, window index |
| 10–12 | Band-limited SNR; safe box clipping; **lock the 18 arms × 5 folds = 90 jobs** | `config.json`, `arms.csv` |
| 13–14 | MediaPipe Face Landmarker v1.1.1 (pinned, SHA-256 checked); the 28 polygons of Li et al. 2024; masks with eyes, lips and nostrils cut out; validity rules | `roi_polygons.json`, `lib/11_masks.py` |
| 15–15D | **Single read of every recording:** landmarks, region RGB traces, video audit and caches; automatic EDA; samples; gallery of consenting participants | `roi_traces/`, `eda/one_read/` |
| 16–18 | Shared HR estimator; face-to-finger delay (median per person); matched window set; per-window quality q | `delay.csv`, `windows_common.csv` |
| 19–22 | Four normalisation arms; classical pulse methods; HR, PRV and derived-RR post-processing | `lib/30–33_*.py` |
| 23–24 | Pinned rPPG-Toolbox (PhysNet, PhysFormer, PURE weights SHA-256 checked); QG-RVF model family with self-tests | `lib/35_models.py`, `model_selftests.csv` |
| 25–28 | Memmap dataset; five-epoch runner that can resume; speed benchmark; queue across two GPUs | `models/{arm}/fold{k}/best.pt` |
| 29–31 | Evaluation on held-out people; person bootstrap, Wilcoxon and Holm tests (H1–H7) | `results/*.csv`, `statistics.json` |
| 32 | Report and figures | `results/report.md` |
| 33 | Video demo (annotated MP4, truth check on a held-out clip) | `demo/` |
| 34–35 | Export ZIP and checkpoint manifest; check the delivered files | `exports/qgrvf_v4_results.zip` |
| Extra cells | Round 2 exploratory analysis (QG_SELECT, QG_MEDIAN); before/after demo; gate diagnosis | `results/round2/` |

**The 18 arms** (`Step 12`):

| Group | Arms |
|---|---|
| Baselines | A1 (raw input), A2 (PhysNet), A3 (pretrained PURE PhysNet) |
| Region controls | R1 (best single region), R2 (uniform weights), R3 (shuffled quality) |
| Proposed | Q1 (QG-RVF), Q2 (QG-RVF + SpO₂ head) |
| Variants | N1–N3 (normalisation); F1 (frequency loss); G1 (augmentation); C1 (RGB + YUV) |
| PhysFormer | P1 (PhysFormer), PG (PhysFormer + gate) |
| Leakage check | DS_A2, DS_Q1 (recording-level split, used only to measure identity leakage) |

**Main settings:**

| Setting | Value |
|---|---|
| Random seed | 42 |
| Window | 300 frames at 30 fps (10 s) |
| Training | 5 epochs, effective batch 8, AdamW (lr 1e-4, weight decay 1e-4), gradient clip 1.0 |
| Region validity | ≥ 25 px, fully inside the frame, valid in ≥ 80 % of frames |
| Window eligibility | face found in ≥ 80 % of frames, ≥ 3 valid regions, complete delay-corrected reference |

---

## 4. Requirements

**Hardware:** a Kaggle Notebook with **GPU T4 × 2**, enough free disk for the frame caches (Step 2 prints the free space), and internet turned on for the first run. Steps 1–22 can also run in a CPU-only session (`CPU_PREPROCESS_SESSION = True`), but training needs the GPUs.

**Software** (Kaggle Python 3 image; missing packages are installed by Step 1):

| Package | Notes |
|---|---|
| `torch` (CUDA) | Pre-installed on Kaggle |
| `mediapipe==1.1.1` | **Pinned**, because the landmark indices define the regions |
| `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib` | |
| `opencv-python-headless`, `h5py`, `psutil` | |
| `kagglehub`, `huggingface_hub` | Dataset access; optional backup |

**Pinned external assets** (downloaded and hash-checked automatically):
- MediaPipe Face Landmarker model, `float16/1`
- [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) at commit `b7500b848f84ad7f86e277b4612563b69f4f88f9`, including `final_model_release/PURE_PhysNet_DiffNormalized.pth` (SHA-256 `cf295ff0…623f8`)

---

## 5. Usage instructions

1. **Create a Kaggle notebook** and upload `kaggle_dlcn_rppg_human.ipynb` (File → Import Notebook).
2. **Attach the dataset:** Add Input → search `dalaoplan/rppg-dlcn` → add version 1. Step 3 finds the mount point by itself.
3. **Settings:** Accelerator → **GPU T4 x2**; Internet → **On**.
4. **Optional backup:** Add-ons → Secrets → add `HF_TOKEN`, then set `HF_REPO_ID` in Step 2B to your **own private** Hugging Face dataset.
   - The value currently in the notebook is the original author's repository. Replace it, or set `HF_REPO_ID = None` to turn the backup off.
   - The backup holds face-derived data, so keep it private.
5. **Run the cells in order.**
   - Every cell prints `START` and `DONE` with the time it took. A traceback without `DONE` means that cell failed.
   - The 90-job training queue (Step 30) can take more than one Kaggle session. Re-run the notebook and it resumes from saved checkpoints. Within an epoch, a `partial.pt` is saved every 10 minutes.
   - In a new session, set `RESTORE_FROM_HF = True` to restore the last backup.
6. **Save the outputs** with Kaggle *Save Version*. Files in `/kaggle/working` are lost when the session ends unless you save a version.
7. **Read the results:**
   - `results/report.md`: main table, with all methods on the same windows and person-bootstrap 95 % CIs
   - `results/hypotheses.csv`: H1–H7 verdicts with Holm-adjusted p-values
   - `results/by_lighting.csv`: results for each lighting condition
   - `exports/qgrvf_v4_results.zip`: everything packed into one file
8. **Demo on your own video (optional):**
   - Attach an `.mp4` as a Kaggle input and set `DEMO_INPUT = "/kaggle/input/<name>/<file>.mp4"` in Step 33.
   - The output is `demo/<name>_annotated.mp4` plus a CSV of HR values.
   - This is an offline demonstration, not a clinical measurement, and numbers from your own video have no ground truth.

**Running outside Kaggle:** paths assume `/kaggle/input` and `/kaggle/working`. Change them in Step 2, and point `QGRVF_TOOLBOX_DIR` to a local rPPG-Toolbox checkout at the pinned commit.

---

## 6. Methodology

For each 10-second window, the pipeline runs these steps:

1. **Face landmarks:** MediaPipe Face Landmarker gives 478 points in every frame (468 face mesh + 10 iris).
2. **Regions:** the 28 polygons of Li et al. (2024) are filled from those points with `cv2.fillPoly`. Eyes, lips and nostrils are cut out. A region counts as valid only if it is fully inside the frame, has at least 25 px, and is valid in at least 80 % of the frames.
3. **Region traces:** the mean R, G and B of every region in every frame gives a 300 × 3 trace per region. Each trace is normalised with a 31-frame moving average: `(v − trend) / (trend + 0.05)`, clipped to ±2.
4. **Regional pulse:** a small 1-D CNN, shared by all regions, turns each trace into a pulse.
5. **Quality score q (label-free):**
   - Run POS on the region's trace.
   - Take the Welch spectrum over 0.7–3 Hz (42–180 bpm).
   - Signal = power within ±0.15 Hz of the peak; noise = the rest of the band.
   - `q = 10 · log10(signal / noise)`.
6. **Gate:** `w = softmax(q / 3 + b)`, with invalid regions masked out. The regional pulse is the weighted sum of the region pulses.
7. **Video branch:** PhysNet (3-D CNN) or PhysFormer (transformer) reads the normalised whole-face clip.
8. **Fusion and HR:** `final = video + λ · regional`. HR is the Welch peak with parabolic interpolation, × 60.
9. **Reference:**
   - The finger pulse arrives later than the face pulse. The delay is found by cross-correlation, and the per-person median is applied (median 0.27 s).
   - Windows where the finger HR and the oximeter HR differ by more than 10 bpm are flagged and reported.
10. **Evaluation:**
    - Person-disjoint 5-fold cross-validation over 96 people. Validation people are used to choose the checkpoint; test people are opened only for evaluation.
    - Results are person-balanced MAE, with person-bootstrap 95 % CIs, paired Wilcoxon tests and Holm correction.
    - A recording-level split (DS arms) is run only to measure how much identity leakage inflates scores.

**Limits** (also reported in the notebook):
- 5 epochs is a fixed budget; 48 of the 90 runs were still improving at epoch 5.
- SpO₂ is exploratory, because an RGB camera has no infrared channel.
- PRV is pulse-rate variability, not ECG heart-rate variability.

---

## 7. Citations

If you use this code, please cite:

```bibtex
@article{sharadha_qgrvf,
  author  = {Sharadha, Shobana Thippeswamy and Dakshayini, M.},
  title   = {Temporal normalization and quality-gated facial region fusion for camera-based heart rate estimation under dynamic nighttime lighting: a participant-disjoint evaluation},
  journal = {PeerJ Computer Science},
  note    = {Under review}
}
```

Please also cite the dataset and methods this work builds on:

- Li Z., Wang K., Xiao H., Liu X., Zhou F., Jiang J., Liu T. (2025). *Exploring Remote Physiological Signal Measurement under Dynamic Lighting Conditions at Night: Dataset, Experiment, and Analysis.* arXiv:2507.04306. (DLCN dataset)
- Li S., Elgendi M., Menon C. (2024). *Optimal facial regions for remote heart rate measurement during physical and cognitive activities.* npj Cardiovascular Health. https://doi.org/10.1038/s44325-024-00033-7 (the 28 regions)
- Wang W., den Brinker A. C., Stuijk S., de Haan G. (2017). *Algorithmic principles of remote PPG.* IEEE Transactions on Biomedical Engineering, 64(7), 1479–1491. (POS)
- Yu Z., Li X., Zhao G. (2019). *Remote photoplethysmograph signal measurement from facial videos using spatio-temporal networks.* BMVC. (PhysNet)
- Yu Z., Shen Y., Shi J., Zhao H., Torr P. H. S., Zhao G. (2022). *PhysFormer: Facial video-based physiological measurement with temporal difference transformer.* CVPR.
- Liu X. et al. (2023). *rPPG-Toolbox: Deep remote PPG toolbox.* NeurIPS Datasets and Benchmarks. https://github.com/ubicomplab/rPPG-Toolbox
- Lugaresi C. et al. (2019). *MediaPipe: A framework for building perception pipelines.* arXiv:1906.08172.

---

## 8. License and contribution guidelines

- **Code:** released under the **[choose a license, e.g. MIT]** license. See `LICENSE`.
- **Third-party components** keep their own licenses:
  - rPPG-Toolbox code and the PURE PhysNet weights
  - MediaPipe and its Face Landmarker model
- **Data:** DLCN is not included. Its use is governed by the DLCN authors' terms. Do not publish face images of participants whose consent flag is not set.
- **Contributions:** please open an issue that describes the problem or idea before sending a pull request.
  - Keep the locked study settings (Step 12) unchanged when reproducing the reported results.
  - Add new experiments as new arms rather than editing existing ones.
- **Contact:** Shobana Thippeswamy Sharadha (corresponding author), Department of Information Science and Engineering, B.M.S. College of Engineering, Bengaluru. Email: shobanats.ise@bmsce.ac.in
