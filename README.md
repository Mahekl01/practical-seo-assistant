# Practical SEO Assistant: AI-Powered Search Visibility & Quality Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/frontend-Streamlit-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Pytest](https://img.shields.io/badge/tests-9%20passed-brightgreen.svg)](tests/)

> **Academic Coursework Project**: AI and Machine Learning  
> **Topic**: Natural Language Processing, Search Engine Optimization, and Content Quality Classification  

---

## 1. Project Overview

**Practical SEO Assistant** is an end-to-end artificial intelligence application that analyzes digital content (pasted text or live webpage URLs) to maximize search visibility and editorial credibility through two complementary engines:

1. **Dual-Model Keyword Engine**: Combines transformer-based semantic embeddings (**KeyBERT** using `all-MiniLM-L6-v2`) with unsupervised statistical text analysis (**YAKE**). Candidate keyphrases are normalized, deduplicated, rewarded with a 15% co-occurrence bonus when discovered by both techniques, and modulated with real search-demand metrics from **Google Trends** (`pytrends`).
2. **EEAT Quality Engine**: Quantifies Google's **Experience, Expertise, Authoritativeness, and Trustworthiness (EEAT)** criteria across 29 distinct linguistic, structural, and metadata features. A trained machine learning classifier predicts **High Quality vs. Low Quality**, transparent 0–100 pillar sub-scores are calculated, and a rule-based engine delivers prioritized, actionable content recommendations.

---

## 2. System Architecture

```
                    ┌───────────────────────────────┐
                    │  Input: Raw Text or Web URL   │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
       ┌────────────────────────────────────────────────────────┐
       │                 Fetcher & Preprocessor                 │
       │  • Trafilatura / BeautifulSoup HTML Metadata Parser    │
       │  • RegEx Cleaning, Textstat Readability Metrics        │
       └───────────────┬────────────────────────┬───────────────┘
                       │                        │
                       ▼                        ▼
       ┌────────────────────────┐      ┌────────────────────────┐
       │     Keyword Engine     │      │      EEAT Engine       │
       │ • KeyBERT (Embeddings) │      │ • 29 Numeric Features  │
       │ • YAKE (Statistical)   │      │ • 4 Pillar Subscores   │
       │ • Min-Max Fusion       │      │ • ML Quality Classifier│
       │ • Google Trends Demand │      │ • Actionable Checklist │
       └───────────────┬────────┘      └────────┬───────────────┘
                       │                        │
                       └───────────┬────────────┘
                                   │
                                   ▼
             ┌───────────────────────────────────────────┐
             │         Unified Pipeline Result           │
             │   Interactive Streamlit GUI Dashboard     │
             │ (Plotly Gauges, Radar Charts, CSV/JSON)   │
             └───────────────────────────────────────────┘
```

---

## 3. Key Features

- **End-to-End URL Ingestion**: Robust webpage fetching with custom User-Agent, timeout protection, author detection (meta tags, rel=author, JSON-LD), publication/modification date parsing, heading hierarchies (H1–H3), and external link analysis.
- **Hybrid Keyword Scoring**:
  $$\text{Relevance} = 0.6 \times \text{KeyBERT}_{\text{norm}} + 0.4 \times \text{YAKE}_{\text{norm}} \quad (\times 1.15 \text{ if found by both})$$
  $$\text{Final Score} = 0.7 \times \text{Relevance} + 0.3 \times \left(\frac{\text{Trend Score}}{100}\right)$$
- **Full Offline Resilience**: Deterministic fallback estimation for Google Trends and heuristic fallback rules for ML classification ensure 100% offline functionality.
- **Four EEAT Pillar Scores**: Granular breakdown of **Experience** (first-person evidence, case studies), **Expertise** (named entities, technical terminology, statistics), **Authoritativeness** (citations, credentials, outbound research links), and **Trustworthiness** (HTTPS, freshness, author bio, spam risk penalties).
- **Benchmarked ML Classifiers**: Evaluated Logistic Regression, Random Forest, Support Vector Machine, and Gradient Boosting under stratified 5-fold cross-validation and hyperparameter tuning.

---

## 4. Empirical Performance Highlights

### A. Keyword Extraction Benchmark (Inspec Evaluation)
Evaluated on gold-standard documents using stemmed exact/subphrase matching:

| Extraction Method | Precision@5 | Recall@5 | F1@5 | Precision@10 | Recall@10 | F1@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KeyBERT Alone** | 0.5400 | 0.4342 | 0.4792 | 0.4000 | 0.6406 | 0.4901 |
| **YAKE Alone** | 0.4400 | 0.3649 | 0.3972 | 0.3100 | 0.5061 | 0.3825 |
| **Combined (Proposed)** | **0.5600** | **0.4485** | **0.4959** | **0.4200** | **0.6640** | **0.5121** |

*The Combined approach achieves the highest F1 score at both $k=5$ (+3.5% over KeyBERT) and $k=10$ (+4.5% over KeyBERT).*

### B. Content Quality ML Classification
Evaluated on balanced dataset (700 rows: 10 real scraped web articles + 690 realistic synthetic domain samples with 8% label noise):

| Model Architecture | 5-Fold CV Accuracy | 5-Fold CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Tuned)** | **0.9214** | **0.9230** | **94.29%** | **93.33%** | **95.89%** | **94.59%** | **0.9364** |
| **Random Forest** | 0.9214 | 0.9230 | 94.29% | 93.33% | 95.89% | 94.59% | 0.9298 |
| **Support Vector Machine** | 0.9214 | 0.9230 | 94.29% | 93.33% | 95.89% | 94.59% | 0.9374 |
| **Gradient Boosting** | 0.9054 | 0.9082 | 93.57% | 93.24% | 94.52% | 0.9388 | 0.9251 |

---

## 5. Folder Structure

```
seo_assistant/
  ├── README.md                   # Documentation and quickstart guide
  ├── requirements.txt            # Python dependencies
  ├── app.py                      # Streamlit graphical dashboard
  ├── src/
  │   ├── __init__.py
  │   ├── preprocess.py           # Text cleaning and word/sentence statistics
  │   ├── fetcher.py              # Robust URL fetcher & HTML metadata parser
  │   ├── keywords.py             # KeyBERT + YAKE extraction and fusion logic
  │   ├── trends.py               # pytrends with cache & deterministic fallback
  │   ├── eeat_features.py        # 29-feature extractor & EEAT 4-pillar subscores
  │   ├── eeat_model.py           # ML training, cross-validation & prediction
  │   ├── suggestions.py          # Prioritized rule-based suggestions & metadata
  │   └── pipeline.py             # Unified analyze() execution pipeline
  ├── scripts/
  │   ├── build_dataset.py        # Scrapes real web pages & integrates dataset
  │   ├── generate_synthetic_data.py # Synthetic domain generator with noise
  │   ├── evaluate_keywords.py    # Benchmark runner on Inspec dataset
  │   └── train_model.py          # Model comparison, tuning & artifact generator
  ├── data/
  │   ├── raw/                    # Raw scraped articles
  │   ├── processed/              # Processed dataset.csv (700 rows)
  │   └── cache/                  # Google Trends JSON cache
  ├── models/
  │   └── eeat_model.joblib       # Serialized best model pipeline
  ├── results/
  │   ├── model_comparison.csv    # Benchmark metrics across 4 models
  │   ├── confusion_matrix.png    # Heatmap of test predictions
  │   ├── roc_curve.png           # Multi-model ROC comparison
  │   ├── feature_importance.png  # Top 15 EEAT feature importances
  │   ├── keyword_benchmark.csv   # Inspec keyword extraction benchmark
  │   └── keyword_benchmark.png   # Inspec evaluation bar chart
  ├── report/
  │   ├── PROJECT_REPORT.md       # Comprehensive 3,000+ words academic report
  │   └── PPT_OUTLINE.md          # 15-slide presentation with viva Q&A
  └── tests/
      └── test_pipeline.py        # 9 unit & integration tests
```

---

## 6. Installation & Setup

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13
- Git

### 1. Clone or Navigate to Directory
```bash
cd seo_assistant
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## 7. Execution Guide

### Step 1: Run Automated Tests
Verify all 9 unit and integration tests pass:
```bash
python -m pytest tests/test_pipeline.py -v
```

### Step 2: (Optional) Rebuild Dataset and Retrain Models
```bash
# Build dataset (scrapes seeds + synthesizes balanced samples)
python scripts/build_dataset.py

# Train models, run 5-fold CV, GridSearchCV, and save plots
python scripts/train_model.py

# Benchmark keyword extraction algorithms
python scripts/evaluate_keywords.py
```

### Step 3: Launch Interactive Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 8. User Interface Walkthrough

1. **Sidebar Input**: Select between "Paste Text" or "Enter URL". Use the 1-click demo buttons ("High Quality" or "Clickbait") to test instantly.
2. **Tab 1 - Overview**: Displays the composite EEAT score gauge, the ML verdict with probability, and the 4-pillar radar chart.
3. **Tab 2 - Keywords & Trends**: Displays top keywords ranked by composite score, interactive distribution charts, and auto-generated title/meta descriptions.
4. **Tab 3 - EEAT Details**: Complete tabular breakdown of all 29 features with pass/attention/fail status against editorial benchmarks.
5. **Tab 4 - Actionable Suggestions**: High, Medium, and Low priority checklists with concrete suggestions.
6. **Tab 5 - Model Performance**: Displays confusion matrices, ROC curves, and feature importance rankings directly from the training runs.
7. **Tab 6 - About & Architecture**: Theoretical framework and pipeline diagram.

---

## 9. Known Limitations & Caveats

1. **Search Engine Algorithms**: Commercial search engines (Google, Bing) use closed-source, proprietary ranking algorithms that combine hundreds of dynamic signals (backlinks, user dwell time, personalization). This tool evaluates *on-page content signals* as outlined in Google's public Search Quality Evaluator Guidelines.
2. **Unofficial Google Trends API**: `pytrends` is an unofficial interface subject to Google rate-limits (HTTP 429). The system implements exponential backoff and a persistent JSON cache, alongside a deterministic offline fallback.
3. **Synthetic Data Composition**: The training corpus combines real scraped web pages with synthetic articles generated from structured templates with Gaussian noise and 8% label noise. While effective for learning discriminative feature boundaries, future iterations should expand the corpus of real-world annotated pages.
