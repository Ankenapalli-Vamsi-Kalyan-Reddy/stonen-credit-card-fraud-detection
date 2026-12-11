🔎 Agentic Credit Card Fraud Detection

A fraud model ranks 24 million card transactions by risk, and an AI agent investigates the flagged ones like an analyst would: it gathers evidence, weighs it, and writes a case report with a recommended action.

▶ Live demo: card-fraud-agent.streamlit.app

<!-- Add a screenshot: save one as docs/app.png and uncomment the next line --> <!-- ![App screenshot](docs/app.png) -->
Results

All numbers are on 2019, a held-out year that was never used for training or model selection.

Model	PR-AUC	ROC-AUC	Fraud caught in top 0.1%	top 0.5%	top 1%
Baseline (transaction + card features)	0.074	0.926	13.3%	32.6%	42.0%
+ merchant/city network features	0.665	0.998	57.2%	86.6%	93.1%
+ GRU sequence embeddings (final)	0.698	0.998	60.2%	88.3%	94.2%

What this means: a fraud team reviewing just the top 1% of transactions (~17,000 of 1.7M) catches 94% of all fraud, compared with 42% for the baseline. For reference, random guessing gives a PR-AUC of 0.0012, the fraud rate.

Merchant and city features drive the biggest gain (PR-AUC 0.07 → 0.67). Fraud clusters: stolen cards get used at the same places.
The sequence model adds a smaller, consistent gain on top, on every metric. It held up on the unseen year with the same margin as on validation.
How it works
32-d embedding +surprise scores
tools
24.4M transactions1991–2020
Feature engineeringDuckDB SQL
GRU sequence modelPyTorch
XGBoostfraud score
Fraud queue
Claude agent
score + reasonscard historymerchant context
Case report:verdict, evidence, action
1. Data

IBM's synthetic credit card transactions (TabFormer, paper): 24,386,900 transactions from 2,000 simulated customers and 6,139 cards, 1991–2020, with 0.12% fraud (29,757 cases). It's synthetic, but realistic: customers travel, fraud comes in bursts, and nothing is anonymised away.

Time-based split, so the model always predicts the future from the past:

Years	Split	Used for
2000–2017	train	learning (20.3M rows, 25,081 frauds)
2018	validation	early stopping and choosing between models
2019	test	scored once, at the end
1991–1999, 2020	history	only so cards have a past; never scored
2. Features (DuckDB window functions over 24M rows)
Group	Examples	Question it answers
Transaction	amount, hour, online, chip, errors, MCC	What is this purchase?
Velocity	card's transactions in the last 1h / 24h / 7d, time since previous	Is the card suddenly busy?
Deviation	amount z-score vs. the card's own past	Is this amount unusual for this card?
Novelty	first time at this merchant / category, state changed	Is the card somewhere new?
Network	new cards seen at this merchant/city in the last 7–30 days, share of activity from new cards	Is this place suddenly attracting many unfamiliar cards?

Every feature uses only data from before the transaction. Network features use windows that end the day before.

3. Sequence model (GRU)

A GRU reads each card's previous 20 transactions (numeric features plus a learned MCC embedding) and is trained, without fraud labels, to predict the card's next transaction. Its outputs become features for XGBoost:

a 32-dimensional embedding of the card's recent behaviour
two "surprise" scores: how badly the GRU predicted this transaction's amount/time and merchant type

The GRU was trained for 3 epochs on 2M sampled windows from the training years (CPU, about 8 minutes).

4. XGBoost

Trained on all training-year frauds plus a 1-in-50 sample of normal transactions, with early stopping on 2018 PR-AUC. Ranking metrics (PR-AUC, recall at top-k%) are used throughout, because accuracy is meaningless at a 0.12% fraud rate.

5. The agent

When an analyst (or a demo visitor) asks for an investigation, a Claude agent gets three tools and decides how to use them:

Tool	Returns
score_and_explain	model score and the top SHAP reasons, in plain English
get_card_history	the card's baseline habits (90 days, ending 24h before the transaction, so a fraud burst can't make itself look "normal") plus the last 24 hours, including in-person location changes and the minutes between them
get_merchant_context	recent volume and new-card surges at the merchant and city

It finishes by calling submit_verdict, a structured schema (verdict, confidence, evidence, counter-evidence, action) that is validated. If the output is invalid, the agent is told what to fix and retries.

Example report (transaction 22140230, abridged):

Verdict: Likely fraud · Confidence: High

A $198.76 swipe in Rome on a card used almost entirely in New York, with physically impossible Rome ↔ Jamaica, NY hops in the preceding hour.

Key evidence

Model score 0.999. Top drivers: sequence pattern, a 47% new-card share in the city, and a first-time merchant.
Impossible in-person travel: Rome → Jamaica, NY in 11 minutes, then back to Rome in 10 minutes.
Rome and this merchant don't appear in the card's 71-transaction baseline (80% New York).
The amount is 3.5× the card's median; spend over 24h is $393.50.

What doesn't fit: the baseline includes some Madrid activity, so European travel isn't unprecedented.

Recommended action: Block and contact customer

The app

Three pages, built with Streamlit:

Overview: the results above
Fraud queue: the riskiest 2019 transactions, filterable by score and place
Investigate: score, reasons, card habits, last-24h activity with impossible-travel warnings, merchant context, the AI analyst's report, and a "reveal the true label" button, so you can check the agent's call

The demo runs on a 32,426-transaction sample of 2019 (all 2,087 frauds plus a random sample of normal transactions) with precomputed features, so it needs no GPU and no PyTorch. Agent calls are cached and limited per session to keep API costs predictable.

Design decisions
No label leakage in the reported model. A variant using merchants' and cities' past fraud rates scored higher on validation (PR-AUC 0.914), but it depends on fraud labels that a real bank only learns weeks later. It was excluded from the final model, and the honest version is reported instead.
One look at the test set. All comparisons and tuning used 2018. 2019 was scored once, at the end. Test scores came in lower than validation (PR-AUC 0.806 → 0.698), as you'd expect when fraud patterns drift year to year.
The agent can't see the answer. Card history is exported without the fraud label, and baselines exclude the 24 hours being investigated.
The model scores, and the agent explains. The agent never overrides the score silently. It must say whether the history and merchant context support or contradict it.
Run it locally
bash
git clone https://github.com/<your-username>/stonen-credit-card-fraud-detection.git
cd stonen-credit-card-fraud-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

echo "ANTHROPIC_API_KEY=sk-ant-..." > .env            # only needed for the agent
streamlit run app.py

Try the agent from the command line:

bash
python agent.py              # investigates the riskiest transaction
python agent.py 22140230     # a specific one
python agent.py 22140230 --json

To rebuild everything from raw data, download credit_card_transactions-ibm_v2.csv into data/raw/, run 01_data.ipynb top to bottom, then run python step2_export.py to regenerate app_data/.

Project structure
├── 01_data.ipynb          # full pipeline: cleaning, features, XGBoost, GRU, evaluation
├── step2_export.py        # builds the small demo dataset in app_data/
├── step2_test.py          # sanity check for tools.py
├── tools.py               # the agent's tools: score/explain, card history, merchant context
├── agent.py               # Claude tool-calling loop with a structured, validated verdict
├── app.py                 # Streamlit app
├── requirements.txt
└── app_data/              # demo data (2019 sample), final model, feature list, results

Stack: Python · DuckDB · XGBoost · PyTorch (GRU) · SHAP · Anthropic Claude API (tool use) · Streamlit

Limitations and next steps
Synthetic data. Results show the method works; real-world numbers would differ.
The demo replays 2019 with precomputed features. Scoring a brand-new transaction live needs the card's and merchant's running statistics, which in production means a streaming pipeline plus a feature store.
Thin baselines for some normal transactions. The demo exports the 30 transactions before each sampled transaction. Fraud cards have many overlapping windows, but some normal cards get a short baseline. Next: export a 91-day window per transaction.
Evaluate the agent itself: run it on a balanced sample of frauds and normal transactions, and measure how often its verdict matches the truth, and at what cost per case.

Inspired by the AWS "Agentic Fraud Detection" workshop architecture (XGBoost, graph features, transaction embeddings and AI agents), rebuilt end to end on open data.