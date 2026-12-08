# DS4002 Project 3: Airbnb Photo Quality and Nightly Price in NYC

This project tests whether the quality of an Airbnb listing's main photo is related to its nightly price in New York City. A random sample of about 2,000 listings from the Inside Airbnb NYC scrape (September 2026) is used. Each listing's main photo is scored by three image-quality models (MUSIQ-KonIQ, MUSIQ-AVA and CLIP-IQA), and nested regression models predict log nightly price from listing details with and without the photo scores.

## Contents of this repository

| Folder / file | What it holds |
|---|---|
| `CS3 Hook Document.pdf` | The hook: the question this case study asks and how to approach it. |
| `Supplemental Materials/` | Background material on the topic and the methods. |
| `SCRIPTS/` | All code, in one notebook: `analysis_pipeline.ipynb` runs every step from the raw data to the final results, in order (steps 1–9). |
| `DATA/` | The raw Inside Airbnb file (`DATA/raw/listings.csv`, 29,918 listings) and `DATA/README.md`, which holds the metadata: provenance, license, ethics, data dictionary and plots. The listing sample, the photo scores and the final analysis dataset are **created by the notebook** and are not in the repository. |
| `OUTPUT/` | Results: fitted models, tables and figures. **Created by the notebook**; not in the repository. |
| `requirements.txt` | Python packages, with the exact versions used. |
| `LICENSE.md` | License for this repository. |

**Results are not included.** Everything the notebook creates (`DATA/intermediate/`, `DATA/final/` and `OUTPUT/`) is listed in `.gitignore`, so you reproduce the results by running the notebook. **Photos are not included either:** listing photos are copyrighted by their owners, so `DATA/photos/` is also git-ignored. Step 1 of the notebook downloads them again from Airbnb's servers.

## 1. Software and platform

**Software**
- **Python 3.11.** Python 3.14 is *not* supported, because the PyTorch build used does not support it yet.
- **Jupyter**, to run `SCRIPTS/analysis_pipeline.ipynb` (installed into the environment in step 3 below). VS Code's notebook editor also works.
- **Or Google Colab**, which needs no local installation (see "Running in Google Colab" below).

**Add-on Python packages** (exact versions are in `requirements.txt`)
| Package | Used for |
|---|---|
| `pandas`, `numpy` | Data handling |
| `requests`, `pillow` | Downloading and opening photos |
| `torch`, `torchvision` | Deep-learning backend for the image-quality models |
| `pyiqa` | Image-quality models: MUSIQ-KonIQ, MUSIQ-AVA, CLIP-IQA |
| `statsmodels`, `patsy`, `scipy` | Regression models, robust standard errors, statistical tests |
| `matplotlib` | Figures |

**Platform**
- Windows 11, on a laptop with an Intel Core Ultra 9 288V CPU and Intel Arc 140V integrated GPU.
- The photo scoring ran on the integrated GPU through PyTorch's Intel GPU (`xpu`) build. Scoring also runs on CPU only, just more slowly, and works on macOS and Linux (see step 3 below).

## 2. Map of documentation

```
DS4002-Project-3/
├── README.md                          This file
├── LICENSE.md                         MIT License
├── .gitignore                         Files git should not track (photos, notebook outputs, virtual environment)
├── requirements.txt                   Pinned Python package versions
├── CS3 Hook Document.pdf              The case-study hook
│
├── Supplemental Materials/
│   └── README.md                      What the folder holds
│
├── SCRIPTS/
│   └── analysis_pipeline.ipynb        The whole pipeline, steps 1–9:
│                                        1 Filter listings, draw the sample, download photos
│                                        2 Score each photo with MUSIQ-KonIQ, MUSIQ-AVA, CLIP-IQA
│                                        3 Clean variables, train/test split, standardize scores
│                                        4 Fit regression models M1, M2, M3 on the training set
│                                        5 Explanatory figures: price by borough/bedrooms, photo-score distributions
│                                        6 Statistical tests: VIF, partial F-test, t-tests, test-set ΔR², bootstrap CI
│                                        7 Test-set error (MAE) by model and borough; M3 photo effects by borough
│                                        8 Draw 100 random photos and build the manual review page
│                                       8b Write our manual review labels for those photos
│                                        9 Summarize the review and refit the models without flagged photos
│
├── DATA/
│   ├── README.md                      Data metadata: summary, provenance, license, ethics, data dictionary, plots
│   ├── raw/
│   │   └── listings.csv               Raw Inside Airbnb NYC data, Sept 2026 scrape (initial data)
│   ├── photos/                        Downloaded listing photos (created by step 1)
│   ├── intermediate/                  (created by steps 1–2)
│   │   ├── sample_listings.csv        The sampled listings (personal host fields removed)
│   │   └── photo_scores.csv           Raw photo scores: id, musiq_koniq, musiq_ava, clipiqa
│   └── final/                         (created by step 3)
│       └── analysis_data.csv          Final dataset used for modelling
│
└── OUTPUT/                            (created by the notebook)
    ├── photo_review.html              Manual photo review page (step 8)
    ├── models/                        (step 4)
    │   ├── m1.pickle                  M1 baseline model (listing details only)
    │   ├── m2.pickle                  M2 photo model (M1 + three photo scores)
    │   ├── m3.pickle                  M3 interaction model (M2 + photo score × borough)
    │   └── model_specs.md             Exact formula, number of parameters and training N for each model
    ├── tables/
    │   ├── dropped_photos.csv         Listings dropped because their photo could not be downloaded (step 1)
    │   ├── dropped_photo_check.csv    Dropped vs kept listings: price, borough and room type (step 1)
    │   ├── score_failures.csv         Photos that failed to score (step 2)
    │   ├── runtime_log.csv            How long downloading and scoring took, and on which device (steps 1–2)
    │   ├── standardization_params.csv Training-set mean and SD used to standardize each score (step 3)
    │   ├── vif.csv                    Variance inflation factors (step 6)
    │   ├── f_test.csv                 Partial F-test, M2 vs M1 (step 6)
    │   ├── t_tests.csv                t-tests for each photo score in M2 (step 6)
    │   ├── hypothesis_test_summary.csv Summary of all test criteria (step 6)
    │   ├── bootstrap_samples.csv      1,000 bootstrap ΔR² values (step 6)
    │   ├── mae_model_comparison.csv   Test-set MAE, median error and R² by model, with bootstrap CIs (step 7)
    │   ├── mae_by_borough.csv         Test-set MAE for each model within each borough group (step 7)
    │   ├── photo_effects_by_borough.csv Effect of each photo score on price in each borough, from M3 (step 7)
    │   ├── photo_review_sample.csv    The 100 listings drawn for the manual review (step 8)
    │   ├── photo_review_results.csv   Label for each reviewed photo (our labels from step 8b, or yours from the review page)
    │   ├── photo_review_summary.csv   Count and % of each review label (step 9)
    │   └── photo_review_robustness.csv F-test and ΔR² with and without flagged photos (step 9)
    └── figures/
        ├── price_by_borough.png           Median nightly price by borough (step 5)
        ├── price_by_bedrooms_room_type.png Median nightly price by bedrooms and room type (step 5)
        ├── photo_score_distributions.png  Histograms of the three photo scores (step 5)
        ├── photo_scores_by_borough.png    Photo scores by borough group (step 5)
        ├── mae_model_comparison.png       Bar chart of test-set MAE by model (step 7)
        ├── mae_by_borough.png             Test-set MAE by model and borough group (step 7)
        └── photo_effects_by_borough.png   M3 photo-score effects with 95% CIs, by borough (step 7)
```

## 3. Instructions for reproducing the results

The repository holds only the raw data and the code. Running `SCRIPTS/analysis_pipeline.ipynb` once creates everything else: the sample, the photos, the photo scores, the analysis dataset, and the models, tables and figures. A full run takes about 30–60 minutes, most of it downloading and scoring the photos.

A new run may not match our results exactly. Airbnb hosts delete or replace photos over time, so a later download can lose a few more listings, recover one, or get a different photo. Scores computed on CPU also differ from the GPU scores in about the 4th decimal place.

All commands are run in a terminal **from the top-level repository folder** (`DS4002-Project-3/`). All random steps use seed 42.

### Step 1: Get the repository

```bash
git clone https://github.com/Surya-Vemulapalli/DS4002-Project-3.git
cd DS4002-Project-3
```

### Step 2: Install Python 3.11

Download Python 3.11 from https://www.python.org/downloads/ and install it.
- On Windows, check that `py -3.11 --version` prints `Python 3.11.x`.
- On macOS/Linux, check that `python3.11 --version` does.

### Step 3: Create a virtual environment and install the packages

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install jupyter
```

**macOS / Linux, or any computer without an Intel GPU.** The `+xpu` packages in `requirements.txt` only work with Intel GPUs, so install the standard CPU builds of PyTorch instead:
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2
.venv/bin/python -m pip install pyiqa==0.1.16 pandas==3.1.1 numpy==2.4.6 statsmodels==0.15.0 \
    patsy==1.0.3 scipy==1.17.1 requests==2.34.2 pillow==13.0.0 matplotlib==3.11.2
.venv/bin/python -m pip install jupyter
```

In the commands below, `PY` means your environment's Python:
- Windows: `.venv\Scripts\python.exe`
- macOS/Linux: `.venv/bin/python`

### Step 4: Run the notebook

```bash
PY -m jupyter notebook SCRIPTS/analysis_pipeline.ipynb
```
(Or open the notebook in VS Code and choose `.venv` as the kernel.)

1. In the first code cell, leave `RUN_PHOTO_STEPS = True`. Set `DEVICE = "cpu"` if you have no Intel GPU, or if the GPU option gives an error; the default `"auto"` uses the Intel GPU, then CUDA, then the CPU.
2. Choose **Run → Run All Cells**. The notebook runs, in order:
   1. **Step 1** (about 2–5 minutes; needs internet)
      - Keeps "Entire home/apt" and "Private room" listings that have a price, bedrooms, bathrooms and minimum nights.
      - Keeps one random listing per host.
      - Draws 500 listings from each of four borough groups: Manhattan, Brooklyn, Queens, and Bronx + Staten Island combined.
      - Downloads each listing's main photo to `DATA/photos/`.
      - Drops listings whose photo can't be downloaded.
   2. **Step 2** (about 20 minutes on the Intel GPU, about 50 minutes on CPU)
      - Scores each photo with the three models. On the first run, pyiqa also downloads the model weights (about 0.5 GB).
      - If it is interrupted, run it again: it resumes where it stopped.
   3. **Step 3** (seconds)
      - Builds the model variables and makes the 80/20 train/test split.
      - Standardizes the photo scores using the training set.
   4. **Step 4** (seconds): fits M1, M2 and M3 on the training rows with HC3 robust standard errors.
   5. **Step 5** (about 10 seconds): saves four explanatory figures.
      - Median nightly price by borough, and by bedrooms and room type, for the 18,767 eligible listings.
      - The photo-score distributions for the final sample.
   6. **Step 6** (seconds): VIF check, partial F-test (M2 vs M1), t-tests for each photo score, test-set ΔR² and its 95% bootstrap CI.
   7. **Step 7** (about 10 seconds)
      - Predicts prices for the test listings with each model and measures the error in dollars (MAE).
      - Computes a 95% bootstrap CI for each model's improvement over M1.
      - Calculates how much each photo score moves price in each borough, using M3.
   8. **Step 8** (seconds): builds the manual photo-review page (see step 6 below).
   - **Step 8b** (instant): writes the labels from our manual review of those photos to `OUTPUT/tables/photo_review_results.csv`.
   9. **Step 9** (seconds): summarizes the review labels and refits M1 and M2 without the flagged photos.

Each step prints its row count after every filtering step. Compare these with the expected values below.

To re-run the analysis later without downloading and scoring the photos again, set `RUN_PHOTO_STEPS = False`. Steps 1–3 are then skipped, and steps 4–9 reuse the `DATA/final/analysis_data.csv` from your full run; this takes under a minute.

### Running in Google Colab (instead of steps 1–4)

1. Open the notebook in Colab: **[Open in Google Colab](COLAB_LINK_PLACEHOLDER)**. (Or, in Colab, choose **File → Open notebook → GitHub**, enter `Surya-Vemulapalli/SKVCS3`, and open `SCRIPTS/analysis_pipeline.ipynb`.)
2. Choose **Runtime → Change runtime type → T4 GPU**, so photo scoring runs on a GPU (a CPU runtime takes 30–90 minutes).
3. Choose **Runtime → Run all**. Step 0.1 of the notebook clones this repository and installs pyiqa. With `COLAB_SAVE_TO_DRIVE = True` (the default) it asks for access to your Google Drive and works in `My Drive/SKVCS3/`, so your photos and results are kept after the session ends.
4. If Colab asks you to restart the session after installing pyiqa, restart it and choose **Run all** again.

Colab uses its own package versions and an NVIDIA GPU, so the scores and results can differ from ours in the last decimal places. To use the photo-review page (step 6 below), download `OUTPUT/photo_review.html` from Drive and open it in your browser.

### Step 5: Check your results against these values

| Check | Our value |
|---|---|
| Listings after filtering (step 1) | 18,767 |
| Listings after one per host (step 1) | 9,518 |
| Sampled listings (step 1) | 2,000 (500 per borough group) |
| Listings with a usable photo | 1,972 (28 dropped)* |
| Train / test rows | 1,578 / 394* |
| Parameters in M1 / M2 / M3 | 11 / 14 / 23 |
| Partial F-test, M2 vs M1 (step 6) | F(3, 1564) = 5.69, p ≈ 0.0007* |
| Test-set ΔR², M2 − M1 (step 6) | 0.0097* |
| Test-set MAE, M1 / M2 / M3 (step 7) | $93.11 / $91.63 / $92.62* |

\* From our run, with photos downloaded on November 16, 2026. Your values can shift a little if photos have disappeared or come back since then.

### Step 6: Reproduce the manual photo review

Step 8 of the notebook randomly picks 100 listings (seed 42) and creates the review page `OUTPUT/photo_review.html`. The labels themselves were given by hand, so they cannot be computed; with the default `USE_OUR_REVIEW_LABELS = True`, step 8b writes the labels from our review, and step 9 reproduces our robustness check. Our review flagged 4 of 100 photos; without them, the F-test p ≈ 0.0007 and test ΔR² = 0.0088.

To do the review yourself instead:
1. Set `USE_OUR_REVIEW_LABELS = False` in the notebook's first code cell, and run the notebook.
2. Open `OUTPUT/photo_review.html` in a web browser (it needs internet to load the photos). Click one label for each photo, then click **Download results** and move `photo_review_results.csv` into `OUTPUT/tables/`.
3. Run the step 9 cells again. They summarize your labels and refit M1 and M2 without the flagged photos.
