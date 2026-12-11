# Earnings Call Sentiment Analysis

This project compares finance-specific dictionary sentiment with FinBERT on earnings-call transcripts and studies how transcript tone relates to post-call abnormal returns.

## Canonical workflow

Run [`earnings_call_sentiment_analysis.ipynb`](earnings_call_sentiment_analysis.ipynb) from top to bottom. It contains the full workflow: transcript construction, dictionary scoring, FinBERT scoring, and regression analysis. Data loading and text preprocessing live in the reusable `earnings_call_analysis/` package. Open the notebook with the repository root as the working directory so those imports resolve. This is the repository's single canonical notebook.

Install the listed packages from the repository root and execute the notebook to regenerate the reports:

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute earnings_call_sentiment_analysis.ipynb \
  --output /tmp/earnings_call_sentiment_analysis.executed.ipynb \
  --ExecutePreprocessor.timeout=-1
```

The notebook writes `outputs/regression_results.csv` and one coefficient plot per abnormal-return outcome to `outputs/`. FinBERT downloads its model from Hugging Face when the notebook reaches that section; inference can take time on a CPU. The course-provided transcript files must be accessible at the URLs in the notebook.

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

## Repository files

- `earnings_call_sentiment_analysis.ipynb` — canonical end-to-end analysis
- `requirements.txt` — Python package requirements
- `description.pdf` — project description/report
