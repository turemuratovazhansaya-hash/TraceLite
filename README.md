# TRACE Lite

TRACE Lite helps an analyst review transaction CSV files, rank operations for manual review, and inspect account relationships. Risk scores and AI text are review aids; they do not establish fraud or guilt.

## Run locally

From this folder in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run ui_part.py
```

Open the local URL printed by Streamlit. If `py` is not installed, create the environment with `python -m venv .venv` instead. For local Gemini responses, put `GEMINI_API_KEY=...` in `.env`. On Render, add the key in the service Environment settings. Keep `.env` out of Git.

## Input CSV

Required columns: `transaction_id`, `timestamp`, `sender_account`, `receiver_account`, `amount`. `timestamp` should contain parseable dates and times. `amount` is kept in the units supplied by the file; the app does not infer a currency. Additional columns are retained in the scored CSV. Optional checked labels such as `reference_label` let the app calculate precision, recall, F1, and the false-alert share among high-risk operations.

The included demo transactions are synthetic. Use synthetic or anonymized files for demonstrations. The blockchain exercise reads a second wallet CSV and does not connect to a live blockchain.

## Risk signals

The engine calculates seven transparent rule signals:

| Signal | Weight | Meaning |
| --- | ---: | --- |
| Amount | 28 | Amount is at least four times the sender's median or reaches the dataset threshold. |
| Night | 12 | Timestamp falls between 00:00 and 05:59 UTC. |
| New recipient | 18 | First sender/recipient pair in the file. |
| Transit | 42 | A short, rapid transfer chain is detected. |
| Burst | 20 | At least four transfers in a one-hour window. |
| Fanout | 22 | At least three distinct recipients in a 24-hour window. |
| Cycle | 26 | Transfer participates in a detected 2–4 account cycle. |

Weights are initial, explainable heuristics for review priority. They are not fitted probabilities and need calibration against verified labels before operational use. Independent amount, night, and new-recipient signals add their weights. The engine uses only the larger weight within each related pair: burst/fanout, and transit/cycle. This keeps overlapping patterns from double-counting the same activity. An optional ML anomaly adds 10. The score is capped at 100. Levels are low 0–39, medium 40–69, and high 70–100. An account score is the highest transaction score involving that account. Up to three contributing rule reasons are displayed per operation. City, account age, and channel are not independent reasons in the current engine.

The graph shows directed transfers, communities, and a focus subgraph around the highest-risk account or selected account, including neighbors up to two steps when available. Fan-in, cycles, and transit chains are additional patterns for an analyst to inspect; they can include legitimate activity.

## AI and limits

Local rule-based recommendations are available without an API key. Gemini features are optional and use `GEMINI_API_KEY` from the server environment. AI text is a draft: check every referenced operation and relationship against the source data. Rule and graph results can miss behavior absent from the file and can flag legitimate activity. Human review is required.

## Saved reports

Demo runs stay in the current session. Signed-in runs and reports are saved through `auth_store.py` (SQLite locally, PostgreSQL on Render) and can be reopened, downloaded, or deleted from the report archive.
