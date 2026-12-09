<div align="center">

# 🎤 Personalized TED Talks Recommendation System

**Content-based · Collaborative · Hybrid recommendations, served through an interactive Streamlit app**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Tasks%201--12-completed-2ea44f)

**Author:** Mutyala Sai Susmitha · Infosys Springboard Internship Project

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [Key Results](#key-results)
3. [How It Works](#how-it-works)
4. [Features of the App](#features-of-the-app)
5. [Screenshots](#screenshots)
6. [Quick Start](#quick-start)
7. [Project Structure](#project-structure)
8. [Datasets](#datasets)
9. [Task-by-Task Summary](#task-by-task-summary)
10. [Evaluation in Detail](#evaluation-in-detail)
11. [Testing and Documentation (Task 12)](#testing-and-documentation-task-12)
12. [Limitations](#limitations)
13. [Future Improvements](#future-improvements)
14. [Acknowledgements](#acknowledgements)
15. [License](#license)

---

## Overview

There are thousands of TED Talks and little time to watch them. This project recommends talks a viewer is likely to enjoy. It converts the text of every talk into numbers (TF-IDF), ranks similar talks with cosine similarity, learns from viewer ratings, blends both signals into a **hybrid model**, measures every model against baselines, and serves the final result in a Streamlit web app.

> **Note on the data:** the viewer ratings are **simulated** (Task 7). The results show that the methods work on a small dataset. They are not a claim about real viewers.

---

## Key Results

| Item | Result |
|---|---|
| Talks in the collection | **4,005** |
| Final model | **Hybrid: 40% collaborative + 60% content** (10 neighbours, text = title + description + tags) |
| Precision@5 (hybrid) | **0.272**, about 2.4 times Random (0.111) |
| Recall@5 (hybrid) | **0.679** |
| Hit rate@5 (hybrid) | **0.916** (9 in 10 viewers get at least one hidden favourite in their top 5) |
| Best possible Precision@5 in this test | 0.40, so the hybrid reaches about 68% of the ceiling |

Measured by hiding 2 liked talks per viewer and asking each model to find them, on fresh splits not used for tuning. Full tables are in [Evaluation in Detail](#evaluation-in-detail).

---

## How It Works

```mermaid
flowchart LR
    A[📥 TED data<br/>4,005 talks] --> B[🧹 Cleaning]
    B --> C[🔤 TF-IDF<br/>title + description + tags]
    C --> D[📚 Content-based<br/>similar talks]
    E[⭐ Simulated ratings<br/>24 viewers] --> F[👥 Collaborative<br/>similar viewers]
    D --> G[🤝 Hybrid<br/>0.6 content + 0.4 collaborative]
    F --> G
    G --> H[🖥️ Streamlit app]
```

- **Content-based:** each talk's title, description and tags become TF-IDF numbers. Talks whose numbers sit close together (cosine similarity) are recommended together.
- **Collaborative:** finds the 10 viewers whose rating history looks most like yours and borrows what they rated highly.
- **Hybrid:** puts both scores on a 0 to 1 scale and blends them: `score = 0.4 × collaborative + 0.6 × content`. Talks you have already rated are hidden.
- **New viewers:** with no history no model beat random guessing, so the app asks new viewers to pick interests or rate a few talks first.

---

## Features of the App

| Page | What you can do |
|---|---|
| 🏠 **Home** | See what the system is, project numbers, how well the final model performs, a topic chart and the most-watched talks |
| 🔎 **Similar to a Talk** | Search or pick a talk (or use quick-pick and 🎲 Surprise me) and get its closest matches |
| 🎯 **Personal Picks** | Choose Hybrid, Content-based or Collaborative, or compare all three side by side. Works for returning viewers (user ID 1 to 24) and new viewers (interests and ratings) |
| ℹ️ **How It Works** | Models in plain English, the evaluation results, the weight experiment and the limitations |

- **Rich recommendation cards:** title, speaker, event, views, topic tags, short description, a Match bar, a line explaining which topics were shared with your taste, and a ▶ Watch on TED link.
- **Input checks:** an empty user ID, an unknown user ID, a search with no results and nothing selected all show a friendly message instead of an error.
- **Live updates:** changing the model or the number of recommendations updates the results without another click.

---

## Screenshots

| Home | Similar to a Talk |
|:---:|:---:|
| <img src="screenshots/t11_01_home_top.png" width="100%"> | <img src="screenshots/t11_03_similar_results.png" width="100%"> |

| Hybrid picks | All three models side by side |
|:---:|:---:|
| <img src="screenshots/t11_07_hybrid.png" width="100%"> | <img src="screenshots/t11_10_compare.png" width="100%"> |

| Empty user ID | Unknown user ID |
|:---:|:---:|
| <img src="screenshots/t11_05_empty_id.png" width="100%"> | <img src="screenshots/t11_06_wrong_id.png" width="100%"> |

| New viewer: interests | How It Works: results |
|:---:|:---:|
| <img src="screenshots/t11_12_new_interests.png" width="100%"> | <img src="screenshots/t11_14_about_results.png" width="100%"> |

---

## Quick Start

**1. Create and activate a virtual environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Command Prompt: `.venv\Scripts\activate.bat`

**2. Install the packages**

```powershell
python -m pip install -r requirements.txt
```

**3. Start the app**

```powershell
python -m streamlit run app.py
```

The browser opens automatically. If it doesn't, go to <http://localhost:8501>. Keep the terminal open while using the app, and press `Ctrl + C` to stop it.

**To follow the work step by step**, open the notebooks in `notebooks/` and run them in order, 01 to 10.

**Requirements:** Python 3.13, `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `ipykernel`, `reportlab` (all listed in `requirements.txt`).

---

## Project Structure

```
Susmitha/
├── app.py                                   Streamlit application (Task 11)
├── requirements.txt                         Python packages
├── requirements-dev.txt                     adds pytest for the tests (Task 12)
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                          light theme for the app
├── data/
│   ├── raw/ted_talks.csv                    original dataset, never modified
│   ├── processed/ted_talks_cleaned.csv      cleaned dataset
│   ├── processed/ted_talks_app.csv         slim copy the app reads, 9 columns (Task 12)
│   └── interaction/
│       ├── user_interactions.csv            simulated ratings and reactions (Task 7)
│       └── user_preferences.csv             favourite interest of each simulated viewer
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda_data_quality.ipynb
│   ├── 03_data_cleaning_preprocessing.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 06_feature_selection_evaluation.ipynb
│   ├── 07_user_interaction_data.ipynb
│   ├── 08_collaborative_filtering.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   └── 10_model_evaluation.ipynb
├── tests/                                   automated tests (Task 12)
├── docs/                                    technical documentation, manual test log (Task 12)
├── reports/                                 PDF and CSV result files from Tasks 7 and 10
└── screenshots/                             app screenshots (Task 11)
```

---

## Datasets

**TED talks**
- **Source:** TED Ultimate Dataset (English file, `ted_talks_en.csv`) from Kaggle, renamed to `ted_talks.csv`
- **Size:** 4,005 talks. The raw file has 19 columns and the cleaned file has 23.
- **Key columns:** `talk_id`, `title`, `speaker_1`, `description`, `topics`, `transcript`, `views`, `url`

**Simulated viewer data (Task 7)**
- 24 simulated viewers (user IDs 1 to 24) and 24 real TED talks (6 each from Technology, Education, Health and Environment)
- 181 interactions: 164 rows with a rating and 17 bookmark-only rows
- The user-talk matrix is 71.5% empty (sparse)
- Generated with simple behaviour rules and a fixed random seed (42). Every row is marked `data_source = simulated`.

---

## Task-by-Task Summary

| Task | What was built | Notebook |
|---|---|---|
| 1. Setup and data collection | Environment, dataset download, first look | `01_data_exploration` |
| 2. EDA and data quality | Missing values, duplicates, text patterns, 14-row cleaning plan | `02_eda_data_quality` |
| 3. Cleaning and preprocessing | Cleaned text and the `combined_text` field | `03_data_cleaning_preprocessing` |
| 4. TF-IDF and similarity | TF-IDF matrix (4005 × 71129) and cosine similarity | `04_tfidf_vectorization` |
| 5. Content-based engine | Reusable function with input checks and "Did you mean" suggestions | `05_content_based_recommendation` |
| 6. Feature selection | Four text-feature experiments, best: title + description + tags | `06_feature_selection_evaluation` |
| 7. Interaction data | Simulated viewers, ratings and user-item matrix | `07_user_interaction_data` |
| 8. Collaborative filtering | User-based model with cosine similarity between viewers | `08_collaborative_filtering` |
| 9. Hybrid model | Weighted blend of content and collaborative scores | `09_hybrid_recommendation` |
| 10. Evaluation and optimization | Baselines, Precision/Recall/Hit rate, weight tuning, cold-start test | `10_model_evaluation` |
| 11. Streamlit app | Working app with search, interests, ratings, all three models, input checks | `app.py` |
| 12. Testing and documentation | 100 automated tests, 20-case manual test log, technical documentation, live deployment | `12_testing` |

<details>
<summary><b>Findings for Tasks 2 to 9 (click to expand)</b></summary>

### Task 2: Data Quality
- No fully duplicate rows and no repeated `talk_id`, `url` or `title`.
- Title, description, topics, transcript and url have no missing values.
- Gaps exist in comments (655), occupations (522), about_speakers (503), all_speakers (4) and recorded_date (1). They are not used for similarity, so the impact is low.

### Task 3: Cleaning
- All 4,005 rows kept, no duplicates found.
- Text lowercased, extra whitespace removed, punctuation handled, original columns preserved.
- `combined_text` created from title, tags, description and transcript.

### Task 4: TF-IDF and Similarity
- Matrix shape **(4005, 71129)**. A talk scores 1.0 with itself, so it is skipped.

| Selected talk | Top-5 similarity | Review |
|---|---|---|
| Averting the climate crisis | 0.23 to 0.27 | All five are climate talks |
| A new strategy in the war on cancer | 0.48 to 0.61 | All five are cancer talks |
| Do schools kill creativity? | 0.25 to 0.32 | Mostly education, one weak match |

### Task 5: Content-Based Engine
- The reusable function `recommend_talks(title)` reproduces the Task 4 results exactly (0.322 to 0.249 for the schools talk).
- TF-IDF is built once (about 7.7 seconds); each recommendation is then a fast lookup (about 0.006 seconds).
- Capital letters and extra spaces are ignored. Misspelled titles give "Did you mean" suggestions; empty or non-text input gives a clear message.
- Scores rank one talk's results only and should not be compared across talks.

### Task 6: Feature Selection
Four feature sets were judged on five talks from different subjects (every recommendation read and marked on-topic or not).

| Experiment | Features | On-topic (of 25) |
|---|---|---|
| 1 | Title only | 12 |
| 2 | Title + Tags | 22 |
| **3** | **Title + Description + Tags** | **25** |
| 4 | Title + Description + Transcript + Tags | 23 |

The transcript added noise (long spoken text outweighed the subject), so **Experiment 3** was chosen. This was a manual check on five talks, so it is the most promising option, not a proven best.

### Task 7: Simulated Data
- Rules: viewers mostly rate their favourite interest 4 or 5 and other topics lower; some watch more than others; loved talks are bookmarked more often.
- Viewers rated their favourite-interest talks much higher (average 4.36) than other talks (average 2.04). Because the rules were written by hand, this pattern is built in, not discovered.

### Task 8: Collaborative Filtering
- Cosine similarity between viewers' rating rows (blanks filled with 0); predicted rating = similarity-weighted average of neighbours' ratings.
- For user 1 the closest viewers were users 2 (0.78), 3 (0.71) and 6 (0.64).
- Weaknesses: a predicted 5.00 can come from one neighbour, 0-filling makes "not rated" look like a rating, new viewers get nothing.

### Task 9: Hybrid
- Take the top 20 from each model, remove duplicates, scale both scores to 0 to 1, then `hybrid = cf_weight × collaborative + (1 − cf_weight) × content`.
- Talks found by both models rank highest (for user 1, a Mars talk scored 0.927).
- The first version used 0.5 / 0.5; Task 10 tuned the weight.

</details>

---

## Evaluation in Detail

**Method.** For each viewer with at least 3 liked talks (19 of 24), 2 liked talks were hidden. Each model recommended 5 talks from those the viewer had not seen. A hidden talk in the list counts as a hit. This was repeated over 30 random splits: 15 to tune the weight and 15 fresh ones to confirm the final choice.

- **Precision@K** = hits ÷ K
- **Recall@K** = hits ÷ number of hidden talks (2)
- **Hit rate@K** = share of viewers with at least one hit
- **Random** and **Popularity** are baselines. A real model has to beat them.

**Final confirmation on fresh splits (K = 5)**

| Model | Precision@5 | Recall@5 | Hit rate@5 |
|---|---|---|---|
| **Hybrid (40% collaborative + 60% content)** | **0.272** | **0.679** | **0.916** |
| Content-based | 0.255 | 0.639 | 0.853 |
| Collaborative | 0.204 | 0.511 | 0.811 |
| Random (baseline) | 0.111 | 0.277 | 0.488 |
| Popularity (baseline) | 0.076 | 0.191 | 0.372 |

**Weight tuning** (collaborative weight from 0 = content only to 1 = collaborative only, tuning splits):

| Collaborative weight | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| Precision@5 | 0.239 | 0.250 | **0.258** | 0.239 | 0.214 | 0.185 |

Precision rose to 0.4 and then fell. Between weights 0.2 and 0.6 it stays between 0.239 and 0.258, so the choice is not fragile.

**Why the hybrid.** It ranked first on all three metrics at both K = 3 and K = 5. Its edge over content-based alone (0.272 vs 0.255) is small compared with the spread between splits (about 0.02 to 0.03), so no large improvement is claimed. Popularity scored below Random because the most popular talks are mostly ones viewers have already seen.

**Cold start.** For brand-new viewers none of the models gave a meaningful advantage over random guessing, and a popularity fallback did worse than Random. This is why the app uses onboarding (interests or a few ratings).

**Scope of these numbers.** Only the 24 talks with ratings can be judged, because an unrated talk is unknown, not irrelevant. The app follows the same Task 9 and Task 10 method (0.4 / 0.6 blend, 10 neighbours, title + description + tags, top 20 from each model before blending). The collaborative part can only suggest the 24 rated talks, while the content part searches all 4,005 talks.

---

## Testing and Documentation (Task 12)

**Live app:** [https://ted-talks-susmi.streamlit.app/](https://ted-talks-susmi.streamlit.app/)

**Demo video:** [https://drive.google.com/file/d/1fBNoSL78LPapqeikbT1XAToZ36N7CvEC/view?usp=sharing](https://drive.google.com/file/d/1fBNoSL78LPapqeikbT1XAToZ36N7CvEC/view?usp=sharing)

**What was done**
- Tested the app with different users: returning viewers (IDs 1 to 24), new viewers (interests and ratings) and casual browsers.
- Tested valid and invalid input: unknown, empty and strange user IDs, empty selections, missing data files.
- Verified the recommendations: a talk is never recommended to itself, rated talks are hidden, scores stay between 0 and 1, and results are repeatable.
- Checked that Streamlit and the models work together by clicking through every page with Streamlit's `AppTest`.
- Fixed a bug found during testing: a talk with an empty topic list showed a "[]" topic pill (`parse_topics` in `app.py`).
- Improved usability: the user-ID box now has a help tip with example IDs, and the "unknown ID" message points to the sample buttons.
- Added a slim data file for hosting (`data/processed/ted_talks_app.csv`, the 9 columns the app uses, about 2.5 MB). The full cleaned file is unchanged.

| What | Where |
|---|---|
| 100 automated tests (data, helpers, three models, invalid input, usability, Streamlit click-through) | `tests/` |
| Test notebook with example outputs | `notebooks/12_testing.ipynb` |
| Manual test log (20 cases, different users and inputs) | `docs/MANUAL_TEST_LOG.md` |
| Technical documentation | `docs/TECHNICAL_DOCUMENTATION.md` |
| Test screenshots | `screenshots/` (files starting with `t12_`) |

**Run the tests**

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

**Deployment:** deployed on Streamlit Community Cloud from this repository (main file `app.py`).

---

## Limitations

- **Simulated data:** ratings were generated with rules written for this project, not collected from real viewers.
- **Only 24 rated talks:** the collaborative model can only suggest those 24 talks, so it adds nothing for the other 3,981.
- **Small data:** 24 viewers, 24 rated talks, 164 ratings, about 71% of the matrix empty. Collaborative predictions can rest on one or two neighbours.
- **Evaluation scope:** only talks with ratings could be judged, and results vary by about 0.02 to 0.03 between splits.
- **Cold start:** new viewers get no benefit from any model without onboarding.
- **Words, not meaning:** TF-IDF matches words, so weak matches can appear, and rare words or names can raise a score without describing the topic.
- **Noisy tokens:** numbers such as "00" and "000" became vocabulary words.
- **Offline metrics only:** Precision and Recall on hidden data do not measure real user satisfaction. A live A/B test would be needed.
- **Match % is relative:** the best result is shown as 100% and the rest are compared with it, so it is not comparable across viewers or talks.

---

## Future Improvements

- Collect real viewer ratings instead of simulated ones.
- Use embeddings that capture meaning, not only words.
- Clean number tokens out of the text features.
- Rate a larger catalogue so more talks can be evaluated.
- Let the app learn from what new viewers click.

---

## Acknowledgements

Talk data from the TED Ultimate Dataset on Kaggle. TED Talks and their content belong to TED Conferences LLC and the speakers. Built with Python, pandas, NumPy, scikit-learn and Streamlit as part of the Infosys Springboard Internship Program.


---

## License

The source code is released under the [MIT License](LICENSE).
The TED talk data comes from a public dataset and stays subject to TED's and the dataset's own terms.
The MIT License covers the code only.
