# Earnings Call Sentiment Analysis

[![CI](https://github.com/Kartikeya9370/earnings-call-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Kartikeya9370/earnings-call-sentiment-analysis/actions/workflows/ci.yml)

This project compares finance-specific dictionary sentiment with FinBERT on earnings-call transcripts and studies how transcript tone relates to abnormal stock returns around the call.

**Question:** which way of measuring the tone of an earnings call (general vs. finance dictionaries, negation handling, a corpus-adapted dictionary, or a finance-domain transformer) best explains the market's abnormal return, and which part of the call (prepared presentation, management's Q&A answers, or the full call) carries the signal?

## Key results

Results below are taken from the stored outputs of [`earnings_call_sentiment_analysis.ipynb`](earnings_call_sentiment_analysis.ipynb); the written report is [`description.pdf`](description.pdf).

- **Sample:** 2,877 earnings calls (163,769 Q&A segments). Regressions use the 2,773 calls with complete outcomes and controls (2,772 for presentation-only measures). Mean length: 3,354 words of presentation, 4,078 words of management answers, 8,951 words for the full call.
- **Full-call tone is the strongest signal.** For every return outcome, the three strongest dictionary measures are full-call measures, and the LM, LM + negation, custom and FinBERT scores all rank full call > presentation > Q&A answers.
- **Domain vocabulary matters.** Loughran–McDonald (LM) and the custom dictionary clearly outperform the general Harvard dictionary (best Harvard specification: Harvard + negation, full call, t = 3.69 for CAR01-ff3). Harvard and LM full-call tone correlate at only 0.49.
- **Negation handling is a small refinement:** LM and negation-adjusted LM full-call tone correlate at 0.995.
- **FinBERT is competitive but not dominant.** It is marginally stronger for CAR01-ff3; the custom full-call dictionary is marginally stronger for the other three outcomes.

Full-call tone, standardized (one-standard-deviation change), OLS with controls for earnings surprise, historical volatility, implied volatility and log assets; HC3 robust standard errors:

| Outcome | Custom dictionary: coef. | t | Adj. R² | FinBERT: coef. | t | Adj. R² |
|---|---:|---:|---:|---:|---:|---:|
| CAR01-ff3 | 0.007170 | 6.66 | 0.0465 | 0.007409 | 6.78 | 0.0475 |
| CAR01-Carhart | 0.007242 | 6.58 | 0.0441 | 0.007149 | 6.42 | 0.0438 |
| CAR-11-ff3 | 0.007242 | 6.58 | 0.0441 | 0.007149 | 6.42 | 0.0438 |
| CAR-11-Carhart | 0.007105 | 6.50 | 0.0453 | 0.007070 | 6.39 | 0.0452 |

All eight estimates have p < 1e-9. Dictionary sizes: Harvard 1,636 positive / 2,005 negative; LM 347 positive / 2,345 negative / 297 uncertainty; custom 131 positive / 119 negative.

## Pipeline

```text
Sample_Calls.csv ─────────────┐
Sample_Calls_Presentations ───┼─> build_master_dataset ─> presentation / Q&A answers / full-call text
Sample_Calls_QA ──────────────┘          (data.py)
        │
        ├─> clean text + word counts (preprocessing.py)
        │      └─> Harvard GI, LM, negation-adjusted and custom dictionary tone (analysis.py)
        ├─> light cleaning, 220-word chunks ─> ProsusAI/finbert ─> P(positive) − P(negative)
        │
        └─> z-scored tone ─> OLS (HC3) on 4 abnormal-return outcomes ─> CSV + coefficient plots (reporting.py)
```

## Canonical workflow

Run [`earnings_call_sentiment_analysis.ipynb`](earnings_call_sentiment_analysis.ipynb) from top to bottom. It contains the full workflow: transcript construction, dictionary scoring, FinBERT scoring, and regression analysis. Data loading, text preprocessing, dictionary scoring, regression-frame preparation and report export live in the reusable `earnings_call_analysis/` package. Open the notebook with the repository root as the working directory so those imports resolve. This is the repository's single canonical notebook.

Install the listed packages from the repository root (Python 3.10 or newer) and execute the notebook to regenerate the reports:

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute earnings_call_sentiment_analysis.ipynb \
  --output /tmp/earnings_call_sentiment_analysis.executed.ipynb \
  --ExecutePreprocessor.timeout=-1
```

The notebook writes `outputs/regression_results.csv` and one coefficient plot per abnormal-return outcome to `outputs/`. FinBERT downloads its model from Hugging Face when the notebook reaches that section; inference can take time on a CPU. The course-provided transcript files must be accessible at the URLs in the notebook.

## Tests and linting

The package tests use small synthetic inputs, so they need neither the course data nor torch/transformers:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

The same checks run in GitHub Actions on Python 3.10 and 3.12 for every push to `main` and every pull request.

## Data sources

The transcript and event data are course-provided inputs. The notebook's **Load the data** cell contains the current Dropbox download URLs; dictionary URLs are in the **Load Harvard and LM dictionaries** section. Keeping the active URLs in those cells avoids having separate copies drift from the code that uses them.

| Input | Purpose | Source |
|---|---|---|
| `Sample_Calls.csv` | Call-level event data, return outcomes, and controls | Course-provided file hosted on Dropbox; URL in the notebook |
| `Sample_Calls_Presentations.feather` | Presentation transcript for each call | Course-provided file hosted on Dropbox; URL in the notebook |
| `Sample_Calls_QA.feather` | Segmented management Q&A transcripts | Course-provided file hosted on Dropbox; URL in the notebook |
| `HarvardGI4.txt` | Harvard General Inquirer sentiment dictionary | Dictionary file hosted on Dropbox; URL in the notebook |
| Loughran–McDonald master dictionary | Finance-specific sentiment terms | Dictionary file hosted on Google Drive; URL in the notebook |
| `ProsusAI/finbert` | Finance-domain transformer checkpoint | [Hugging Face model page](https://huggingface.co/ProsusAI/finbert) |

The course-file links may require the original share permissions. If a link is unavailable, obtain the corresponding course-provided file and update that input's loading cell. The project does not include the transcript datasets in the repository.

## Analysis

The notebook joins the event, presentation, and Q&A data on `file_name`, then creates presentation-only, Q&A, and full-call text. It compares Harvard General Inquirer, Loughran–McDonald, negation-adjusted and custom dictionary scores with FinBERT. OLS models with HC3 robust standard errors evaluate the relationship between sentiment and several abnormal-return measures. The exported CSV records each estimate, robust standard error, 95% confidence interval, t-statistic, p-value, adjusted R², and sample size. Coefficient plots use the same notebook-generated estimates; they do not contain hand-entered results.

## Limitations

- The stored notebook outputs come from the original Colab run (T4 GPU), made before the helpers moved into `earnings_call_analysis/`. The report-export cell (section 13) has not been executed in the stored copy, so `outputs/` is not part of the repository yet.
- The stored outputs show identical estimates for `CAR01-Carhart` and `CAR-11-ff3` in every model, which suggests those two columns may be identical in the input file. Check the data before reading them as separate results.
- Each sentiment measure enters its own regression; there is no joint (horse-race) model, and comparing many measures across four outcomes raises multiple-testing concerns.
- Standard errors are heteroskedasticity-robust (HC3) but not clustered by firm or date, and the models have no industry or time fixed effects.
- Results are in-sample. Operator and safe-harbor boilerplate is not removed before scoring.
- The transcript data are course-provided and are not redistributed here.

## Repository files

- `earnings_call_sentiment_analysis.ipynb` — canonical end-to-end analysis
- `earnings_call_analysis/` — reusable package
  - `data.py` — load transcripts and dictionaries; assemble one row per call
  - `preprocessing.py` — text cleaning for dictionaries and light cleaning for FinBERT
  - `analysis.py` — dictionary counts, tone, and regression-frame preparation
  - `reporting.py` — regression CSV and coefficient plots
- `tests/` — pytest suite for the package
- `requirements.txt` — full notebook environment (including torch and transformers)
- `requirements-dev.txt` — lightweight test and lint environment used by CI
- `pyproject.toml` — pytest and ruff configuration
- `description.pdf` — written project report (EDHEC, NLP for Data Science and AI, April 2026)
