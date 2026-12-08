# Do Better Photos Mean Higher Prices? Airbnb Listings in New York City

*DS4002 Project 3 (case study)*

When you browse Airbnb, the first thing you see is each listing's main photo. This project asks a simple question: **do listings with better-looking photos charge more per night?**

To find out, we use about 2,000 New York City listings from Inside Airbnb, a public dataset collected in September 2026. A computer rates each listing's main photo using three image-quality models (MUSIQ-KonIQ, MUSIQ-AVA and CLIP-IQA). Then we build regression models that predict a listing's nightly price:
- one using only the listing's details (room type, number of bedrooms, borough, and so on), and
- one that also uses the photo ratings.

If adding the photo ratings makes the price predictions noticeably better, photo quality is linked to price.

### Words you'll see

| Term | What it means here |
|---|---|
| Regression model | A formula that predicts one number (price) from other information about a listing. |
| Log price | The natural logarithm of the price. Using it means the models talk about *percentage* changes in price, and a few very expensive listings don't dominate. |
| Training set / test set | We build the models on 80% of the listings (training) and check how well they predict the other 20%, which they have never seen (test). |
| Standardized score | A photo rating rescaled so that its average is 0 and a one-unit change means "one standard deviation better." This puts the three ratings on the same scale. |
| p-value | Roughly, how surprising a result would be if photos had no real link to price. Below 0.05 counts as statistically significant. |
| R² | The share of the variation in (log) price that a model explains, from 0 to 1. ΔR² is how much it goes up when the photo ratings are added. |
| MAE | Mean absolute error: on average, how many dollars a model's price prediction is off by. |
| Bootstrap confidence interval | A range for a result, found by re-sampling the test listings 1,000 times. If the range includes 0, the improvement could be due to chance. |
| GPU | Graphics processor. It rates photos much faster than the regular processor (CPU). |

## What's in this repository

| Folder / file | What it holds |
|---|---|
| `CS3 Hook Document.pdf` | The hook: the question this case study asks and how to approach it. |
| `Supplemental Materials/` | Background material on the topic and the methods. |
| `SCRIPTS/` | All of the code, in one Jupyter notebook: `analysis_pipeline.ipynb`. It runs every step, in order, from the raw data to the final results. |
| `DATA/` | The raw Inside Airbnb data (`DATA/raw/listings.csv`, 29,918 listings) and `DATA/README.md`, which explains where the data comes from, what each column means, and the ethical and license considerations. |
| `requirements.txt` | The Python packages the code needs, with the exact versions we used. |
| `LICENSE.md` | The license for this repository (MIT). |

**The results are not included; you create them.** Running the notebook builds everything else: the listing sample, the photo ratings, the final dataset, and all of the models, tables and figures. These go into `DATA/intermediate/`, `DATA/final/` and `OUTPUT/`, which are listed in `.gitignore` so that git doesn't save them.

**The photos are not included either.** Listing photos belong to the hosts who took them, so we can't share them. The notebook downloads them again from Airbnb into `DATA/photos/` (also ignored by git).

## 1. Software and platform

**What you need**
- **Python 3.11.** Newer versions such as 3.14 won't work yet, because the version of PyTorch we use doesn't support them.
- **Jupyter** (installed in Part C below) or **VS Code**, to open and run the notebook.
- **Or Google Colab**, which runs in your browser and needs nothing installed (see "Running in Google Colab" below).

**Python packages** (exact versions are in `requirements.txt`)
| Package | What it's used for |
|---|---|
| `pandas`, `numpy` | Working with tables of data |
| `requests`, `pillow` | Downloading and opening the photos |
| `torch`, `torchvision` | Running the image-quality models (PyTorch) |
| `pyiqa` | The image-quality models themselves: MUSIQ-KonIQ, MUSIQ-AVA, CLIP-IQA |
| `statsmodels`, `patsy`, `scipy` | Regression models and statistical tests |
| `matplotlib` | Charts |

**The computer we used**
- A Windows 11 laptop with an Intel Core Ultra 9 288V processor and an Intel Arc 140V graphics chip.
- The photos were rated on the Intel graphics chip, using the Intel GPU (`xpu`) version of PyTorch. The code also works without it (on the regular processor, just more slowly) and on macOS and Linux.

## 2. Map of documentation

```
SKVCS3/
├── README.md                          This file
├── CS3 Hook Document.pdf              The case-study hook
├── LICENSE.md                         MIT License
├── requirements.txt                   Python packages and versions
├── .gitignore                         Files git should not save (photos, results, virtual environment)
│
├── Supplemental Materials/
│   ├── README.md                      What each source is and why it is useful
│   ├── references.md                  Full citations for the sources
│   └── (PDFs)                         The blog post and articles
│
├── SCRIPTS/
│   └── analysis_pipeline.ipynb        The whole project, in steps 1–9 (see Part D below)
│
├── DATA/
│   ├── README.md                      About the data: source, license, ethics, column descriptions
│   ├── raw/
│   │   └── listings.csv               The raw Inside Airbnb NYC data (September 2026)
│   ├── photos/                        Downloaded listing photos            (created by step 1)
│   ├── intermediate/                                                       (created by steps 1–2)
│   │   ├── sample_listings.csv        The ~2,000 sampled listings, with hosts' personal details removed
│   │   └── photo_scores.csv           The three photo ratings for each listing
│   └── final/                                                              (created by step 3)
│       └── analysis_data.csv          The final dataset the models use
│
└── OUTPUT/                                                                 (created by the notebook)
    ├── photo_review.html              Web page for checking photos by hand  (step 8)
    ├── models/                        The fitted models M1, M2 and M3, and their formulas (step 4)
    ├── tables/                        Results tables (steps 1–9), for example:
    │   ├── t_tests.csv                    Is each photo rating linked to price? (step 6)
    │   ├── hypothesis_test_summary.csv    Summary of all the statistical tests (step 6)
    │   ├── mae_model_comparison.csv       Prediction error in dollars for each model (step 7)
    │   └── photo_effects_by_borough.csv   How much photos matter in each borough (step 7)
    └── figures/                       Charts of prices, photo ratings and model results (steps 5 and 7)
```

## 3. How to reproduce the results

One notebook does all the work. The first time you run it, it takes about **30–60 minutes**, mostly to download and rate about 2,000 photos.

Your numbers may differ slightly from ours. Hosts delete or change their photos over time, so a later download may lose a few more listings (or find one that was missing before). Photo ratings made on a regular processor (CPU) also differ from our graphics-chip ratings in about the 4th decimal place. Everything random in the notebook uses the same starting point (seed 42), so the rest is repeatable.

Run all commands in a terminal, **inside the repository folder** (`SKVCS3/`).

### Part A: Download the repository

```bash
git clone https://github.com/Surya-Vemulapalli/SKVCS3.git
cd SKVCS3
```

### Part B: Install Python 3.11

Download Python 3.11 from https://www.python.org/downloads/ and install it. To check that it worked:
- On Windows, `py -3.11 --version` should print `Python 3.11.x`.
- On macOS/Linux, `python3.11 --version` should.

### Part C: Set up a virtual environment

A virtual environment is a private folder (`.venv`) that holds this project's packages, so they don't clash with other Python projects on your computer.

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install jupyter
```

**macOS / Linux, or any computer without an Intel graphics chip.** The packages marked `+xpu` in `requirements.txt` only work on Intel graphics chips, so install the regular version of PyTorch instead:
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2
.venv/bin/python -m pip install pyiqa==0.1.16 pandas==3.1.1 numpy==2.4.6 statsmodels==0.15.0 \
    patsy==1.0.3 scipy==1.17.1 requests==2.34.2 pillow==13.0.0 matplotlib==3.11.2
.venv/bin/python -m pip install jupyter
```

Below, `PY` stands for the Python inside your virtual environment:
- Windows: `.venv\Scripts\python.exe`
- macOS/Linux: `.venv/bin/python`

### Part D: Run the notebook

Open the notebook:
```bash
PY -m jupyter notebook SCRIPTS/analysis_pipeline.ipynb
```
(Or open it in VS Code and choose `.venv` as the kernel.)

1. Look at the settings in the first code cell. Leave `RUN_PHOTO_STEPS = True`. If your computer has no Intel graphics chip, or you get an error in step 2, set `DEVICE = "cpu"`.
2. Choose **Run → Run All Cells**. The notebook then runs these steps in order:

| Step | What it does | Time |
|---|---|---|
| 1 | **Picks the listings and downloads their photos.** Keeps whole homes and private rooms that list a price, bedrooms, bathrooms and minimum stay; keeps one listing per host; randomly picks 500 listings from each of four borough groups (Manhattan, Brooklyn, Queens, and the Bronx + Staten Island together); downloads each main photo, and drops listings whose photo no longer exists. | 2–5 min (needs internet) |
| 2 | **Rates each photo** with the three image-quality models. The first time, it also downloads the models (about 0.5 GB). If it gets interrupted, run it again and it continues where it stopped. | ~20 min on a GPU, ~50 min on a CPU |
| 3 | **Builds the final dataset.** Turns prices into numbers and takes their log, creates yes/no columns (such as "is it in Brooklyn?"), splits the listings 80/20 into training and test sets, and standardizes the photo ratings. | seconds |
| 4 | **Fits three models** on the training set. M1 uses listing details only. M2 adds the three photo ratings. M3 also lets the effect of photos be different in each borough. | seconds |
| 5 | **Draws descriptive charts:** typical price by borough and by number of bedrooms, and how the photo ratings are spread out. | ~10 s |
| 6 | **Runs the statistical tests.** Do the photo ratings improve M1 (F-test)? Is each rating linked to price (t-tests)? How much does R² go up on the test set, and is that more than chance (bootstrap)? It first checks that the three ratings aren't too similar to each other (VIF). | seconds |
| 7 | **Measures prediction error in dollars** (MAE) for each model, overall and in each borough, and uses M3 to show how much photos matter in each borough. | ~10 s |
| 8 | **Builds a web page for checking 100 random photos by hand**, to see whether any are fake, heavily edited, or not of the listing (see Part F). | seconds |
| 8b | **Fills in our own answers** from that hand check. | instant |
| 9 | **Repeats the main test without the photos we flagged**, to check that they don't change the conclusion. | seconds |

Each step prints how many listings are left after each filter, so you can compare with the numbers in Part E.

**Running it again later?** Set `RUN_PHOTO_STEPS = False` to skip steps 1–3 (downloading and rating the photos) and reuse the dataset from your first run. The rest takes under a minute.

### Running in Google Colab (instead of Parts A–D)

Google Colab runs the notebook in your browser, on Google's computers, so you don't need to install anything.

1. Open the notebook in Colab: **[Open in Google Colab](https://colab.research.google.com/github/Surya-Vemulapalli/SKVCS3/blob/main/SCRIPTS/analysis_pipeline.ipynb)**. (Or, in Colab, choose **File → Open notebook → GitHub**, type `Surya-Vemulapalli/SKVCS3`, and open `SCRIPTS/analysis_pipeline.ipynb`.)
2. Choose **Runtime → Change runtime type → T4 GPU**, so the photos are rated on a GPU. Without it, step 2 takes 30–90 minutes.
3. Choose **Runtime → Run all**. The notebook first copies this repository into Colab and installs `pyiqa`. It asks for permission to use your Google Drive, and saves everything in `My Drive/SKVCS3/`, so your photos and results are still there after you close Colab. (To skip Google Drive, set `COLAB_SAVE_TO_DRIVE = False`; then your files disappear when the session ends.)
4. If Colab asks you to restart the session after installing `pyiqa`, restart it and choose **Run all** again.

Colab uses its own package versions and a different GPU, so your results can differ from ours in the last decimal places. To use the photo-checking page (Part F), download `OUTPUT/photo_review.html` from your Google Drive and open it in your browser.

### Part E: Check your results

Compare your numbers with ours:

| What to check | Our value |
|---|---|
| Listings after filtering (step 1) | 18,767 |
| Listings after keeping one per host (step 1) | 9,518 |
| Listings sampled (step 1) | 2,000 (500 per borough group) |
| Listings with a usable photo | 1,972 (28 dropped)* |
| Training / test listings | 1,578 / 394* |
| Number of coefficients in M1 / M2 / M3 | 11 / 14 / 23 |
| F-test: do photo ratings improve M1? (step 6) | F(3, 1564) = 5.69, p ≈ 0.0007* |
| Increase in test-set R² from adding photos (step 6) | 0.0097* |
| Average prediction error, M1 / M2 / M3 (step 7) | $93.11 / $91.63 / $92.62* |

\* From our run, with photos downloaded on November 16, 2026. Your values can be slightly different if photos have been deleted (or restored) since then.

### Part F: The hand check of 100 photos

The image-quality models can't tell whether a photo is real. A computer-generated image or a heavily edited photo could still get a high rating. So we checked 100 random photos by hand. Step 8 picks the photos (the same 100 every time) and makes the web page `OUTPUT/photo_review.html` for checking them.

Because people did the checking, the answers can't be calculated. Instead, step 8b fills in our answers (`USE_OUR_REVIEW_LABELS = True` in the settings), and step 9 repeats our check. We flagged 4 of the 100 photos as not showing the listing; without them, the results barely changed (F-test p ≈ 0.0007, test-set R² increase 0.0088).

To do the check yourself:
1. Set `USE_OUR_REVIEW_LABELS = False` in the notebook's first code cell, and run the notebook.
2. Open `OUTPUT/photo_review.html` in your web browser (it needs internet to show the photos). Pick one label for each photo, then click **Download results** and move the downloaded `photo_review_results.csv` into `OUTPUT/tables/`.
3. Run the step 9 cells again. They summarize your answers and repeat the test without the photos you flagged.
