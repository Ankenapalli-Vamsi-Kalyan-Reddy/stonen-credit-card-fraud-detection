"""
tools.py - everything the agent and the app need to look at a transaction.

Loads the files in app_data/ once, then offers 4 functions:
    get_fraud_queue(n)          riskiest transactions in the demo data
    score_and_explain(tx_id)    model score + top reasons (SHAP)
    get_card_history(tx_id, n)  the card's previous n transactions + a short summary
    get_merchant_context(tx_id) what's been happening at this merchant and city lately
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

DATA = Path(__file__).parent / "app_data"

# ---------------------------------------------------------------- load once
FEATURES = json.load(open(DATA / "features.json"))
DEMO = pd.read_parquet(DATA / "demo_transactions.parquet").set_index("tx_id")
HIST = pd.read_parquet(DATA / "card_history.parquet")
DEMO["ts"] = pd.to_datetime(DEMO["ts"])
HIST["ts"] = pd.to_datetime(HIST["ts"])

# Card habits are learned from a baseline that ENDS 24h before the transaction, so a burst of
# suspicious activity (e.g. several Rome purchases the same day) can't make itself look "usual".
RECENT_HOURS = 24
BASELINE_DAYS = 90
MODEL = xgb.Booster()
MODEL.load_model(str(DATA / "model.json"))

SEQ_COLS = [f for f in FEATURES if f.startswith("e") and f[1:].isdigit()]   # e0..e31

LABELS = {
    "amount": "transaction amount ($)",
    "log_amount": "transaction amount (log scale)",
    "is_refund": "is a refund",
    "hour": "hour of day",
    "dow": "day of week",
    "is_online": "online purchase",
    "is_chip": "chip used",
    "has_error": "had a processing error",
    "mcc": "merchant category code",
    "card_tx_1h": "card's transactions in last hour",
    "card_tx_24h": "card's transactions in last 24h",
    "card_amt_24h": "card's spend in last 24h ($)",
    "card_tx_7d": "card's transactions in last 7 days",
    "secs_since_prev": "seconds since card's previous transaction",
    "card_avg_amt": "card's usual (average) amount ($)",
    "card_std_amt": "card's usual spread of amounts ($)",
    "amt_zscore": "how unusual the amount is for this card (z-score)",
    "new_merchant": "first time this card used this merchant",
    "new_mcc": "first time this card used this merchant category",
    "state_changed": "different state from card's previous transaction",
    "card_tx_number": "how many transactions this card has had",
    "m_tx_30d": "merchant's transactions in last 30 days",
    "m_new_cards_7d": "new cards seen at merchant in last 7 days",
    "m_new_share_30d": "share of merchant's recent transactions from new cards",
    "c_tx_30d": "city's transactions in last 30 days",
    "c_new_cards_7d": "new cards seen in this city in last 7 days",
    "c_new_share_30d": "share of city's recent transactions from new cards",
    "surprise_num": "how surprising the amount/time is vs. card's recent pattern (sequence model)",
    "surprise_mcc": "how surprising the merchant type is vs. card's recent pattern (sequence model)",
    "sequence_pattern": "card's recent behaviour pattern (sequence-model embedding)",
}


def _num(v):
    """Make numpy / pandas values JSON-friendly."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    if isinstance(v, pd.Timestamp):
        return str(v)
    return v


def _check(tx_id):
    tx_id = int(tx_id)
    if tx_id not in DEMO.index:
        raise ValueError(f"tx_id {tx_id} is not in the demo data")
    return tx_id


def get_fraud_queue(n=20):
    """The n riskiest transactions, highest score first."""
    q = DEMO.sort_values("score", ascending=False).head(n)
    return [
        {"tx_id": int(i), "score": _num(r.score), "ts": str(r.ts), "amount": _num(r.amount),
         "merchant_city": r.merchant_city, "merchant_state": r.merchant_state, "mcc": _num(r.mcc)}
        for i, r in q.iterrows()
    ]


def score_and_explain(tx_id, top_k=5):
    """Model score for one transaction, plus the features that pushed it up or down most."""
    tx_id = _check(tx_id)
    row = DEMO.loc[[tx_id], FEATURES]
    dm = xgb.DMatrix(row)
    score = float(MODEL.predict(dm)[0])
    contrib = pd.Series(MODEL.predict(dm, pred_contribs=True)[0][:-1], index=FEATURES)

    # the 32 embedding numbers mean nothing one by one -> report them as one combined reason
    seq_total = contrib[SEQ_COLS].sum()
    contrib = contrib.drop(SEQ_COLS)
    contrib["sequence_pattern"] = seq_total

    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_k)
    reasons = []
    for f, c in top.items():
        value = None if f == "sequence_pattern" else _num(DEMO.at[tx_id, f])
        reasons.append({
            "feature": f,
            "meaning": LABELS.get(f, f),
            "value": value,
            "effect": "raises risk" if c > 0 else "lowers risk",
            "strength": round(abs(float(c)), 3),
        })

    r = DEMO.loc[tx_id]
    return {
        "tx_id": tx_id,
        "score": round(score, 4),
        "risk_level": "high" if score >= 0.5 else "medium" if score >= 0.1 else "low",
        "transaction": {"ts": str(r.ts), "amount": _num(r.amount), "merchant_id": _num(r.merchant_id),
                        "merchant_city": r.merchant_city, "merchant_state": r.merchant_state,
                        "mcc": _num(r.mcc), "use_chip": r.use_chip,
                        "errors": r.errors if isinstance(r.errors, str) and r.errors else None},
        "top_reasons": reasons,
    }


def _place(x):
    """City + state/country, or ONLINE."""
    if x.merchant_city == "ONLINE":
        return "ONLINE"
    return f"{x.merchant_city}, {x.merchant_state}" if isinstance(x.merchant_state, str) else str(x.merchant_city)


def get_card_history(tx_id, n=20):
    """
    The card's history strictly BEFORE this transaction, split in two:
      baseline  - habits from the 90 days that end 24h before this transaction
      last_24h  - the recent activity being investigated, with location jumps and time gaps
    plus the last n transactions for reference.
    """
    tx_id = _check(tx_id)
    r = DEMO.loc[tx_id]
    ts = r.ts

    card = HIST[(HIST.user_id == r.user_id) & (HIST.card_id == r.card_id)]
    # strictly earlier in time (tx_id only breaks ties) -> no peeking at later transactions
    past = card[(card.ts < ts) | ((card.ts == ts) & (card.tx_id < tx_id))].sort_values(["ts", "tx_id"])
    if past.empty:
        return {"tx_id": tx_id, "baseline": None, "last_24h": [], "history": [],
                "summary": "no earlier transactions for this card"}

    cutoff = ts - pd.Timedelta(hours=RECENT_HOURS)
    base = past[(past.ts < cutoff) & (past.ts >= ts - pd.Timedelta(days=BASELINE_DAYS))]
    recent = past[past.ts >= cutoff]
    this_place = _place(r)

    # ---- baseline habits (older than 24h)
    if base.empty:
        baseline = {"note": f"no activity between {BASELINE_DAYS} days and 24h before this transaction; "
                            "habits can't be judged"}
    else:
        med = base.amount.median()
        offline = base[base.merchant_city != "ONLINE"]
        baseline = {
            "period": f"{base.ts.min().date()} to {base.ts.max().date()}",
            "n_transactions": len(base),
            "median_amount": _num(med),
            "p95_amount": _num(base.amount.quantile(0.95)),
            "max_amount": _num(base.amount.max()),
            "share_online": round(float((base.merchant_city == "ONLINE").mean()), 2),
            "usual_states": {k: round(float(v), 2) for k, v in
                             offline.merchant_state.dropna().value_counts(normalize=True).head(3).items()},
            "usual_cities": {k: round(float(v), 2) for k, v in
                             offline.merchant_city.value_counts(normalize=True).head(3).items()},
            "this_amount_vs_median": _num(r.amount / med) if med else None,
            "this_state_seen_in_baseline": bool((base.merchant_state == r.merchant_state).any())
                                           if isinstance(r.merchant_state, str) else None,
            "this_city_seen_in_baseline": bool((base.merchant_city == r.merchant_city).any()),
            "this_merchant_seen_in_baseline": bool((base.merchant_id == r.merchant_id).any())
                                              if "merchant_id" in base else None,
        }

    # ---- last 24h, including this transaction at the end, with in-person location jumps
    seq = [(x.ts, _place(x), x.amount, x.mcc) for x in recent.itertuples()] + [(ts, this_place, r.amount, r.mcc)]
    last_24h = [{"minutes_before_this": round((ts - t).total_seconds() / 60, 1), "amount": _num(a),
                 "place": p, "mcc": _num(m)} for t, p, a, m in seq[:-1]]
    jumps = []
    prev = None
    for t, p, a, m in seq:
        if p == "ONLINE":
            continue
        if prev and prev[1] != p:
            jumps.append({"from": prev[1], "to": p,
                          "minutes_apart": round((t - prev[0]).total_seconds() / 60, 1),
                          "includes_this_transaction": t == ts})
        prev = (t, p)

    history = [{"ts": str(x.ts), "amount": _num(x.amount), "place": _place(x), "mcc": _num(x.mcc),
                "in_last_24h": bool(x.ts >= cutoff)} for x in past.tail(n).itertuples()]

    return {
        "tx_id": tx_id,
        "this_transaction": {"ts": str(ts), "amount": _num(r.amount), "place": this_place},
        "baseline": baseline,
        "last_24h": {"n_transactions": len(recent),
                     "spend": _num(recent.amount.sum()),
                     "transactions": last_24h,
                     "in_person_location_changes": jumps},
        "history": history,
    }


def get_merchant_context(tx_id):
    """Recent activity at this transaction's merchant and city (computed from past days only)."""
    tx_id = _check(tx_id)
    r = DEMO.loc[tx_id]
    return {
        "tx_id": tx_id,
        "merchant_id": _num(r.merchant_id),
        "merchant_city": r.merchant_city,
        "merchant_state": r.merchant_state,
        "merchant": {"transactions_30d": _num(r.m_tx_30d),
                     "new_cards_7d": _num(r.m_new_cards_7d),
                     "share_new_cards_30d": _num(r.m_new_share_30d)},
        "city": {"transactions_30d": _num(r.c_tx_30d),
                 "new_cards_7d": _num(r.c_new_cards_7d),
                 "share_new_cards_30d": _num(r.c_new_share_30d)},
    }