"""
app.py - the website for the Agentic Fraud Detection project.

Run locally (from the fraud_detection folder):
    streamlit run app.py

Pages:
    Overview     - results on the held-out 2019 test year
    Fraud queue  - riskiest transactions, with filters
    Investigate  - score, reasons, card history, merchant context, and the AI agent's report
"""
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import tools

load_dotenv()
st.set_page_config(page_title="Agentic Fraud Detection", page_icon="🔎", layout="wide")

MAX_AGENT_RUNS = 5                                   # per visitor session, protects your API credit
HAS_KEY = bool(os.getenv("ANTHROPIC_API_KEY"))
DEMO = tools.DEMO                                    # the 32k demo transactions (indexed by tx_id)


# ---------------------------------------------------------------- helpers
def place(r):
    return "ONLINE" if r.merchant_city == "ONLINE" else f"{r.merchant_city}, {r.merchant_state}"


@st.cache_data(show_spinner=False)
def queue_table():
    q = DEMO.reset_index().sort_values("score", ascending=False)
    q["place"] = [place(r) for r in q.itertuples()]
    return q[["tx_id", "score", "ts", "amount", "place", "mcc", "is_fraud"]]


@st.cache_data(show_spinner=False, max_entries=200)
def run_agent(tx_id):
    """Cached across all visitors: the same transaction is only investigated once."""
    import agent                                     # imported here so the app works without a key
    return agent.investigate(int(tx_id))


def go_investigate(tx_id):
    st.session_state.tx = int(tx_id)
    st.session_state.page = "Investigate"


if "page" not in st.session_state:
    st.session_state.page = "Overview"
if "tx" not in st.session_state:
    st.session_state.tx = int(queue_table().iloc[0].tx_id)
if "agent_runs" not in st.session_state:
    st.session_state.agent_runs = 0

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🔎 Fraud Detection")
    st.radio("Page", ["Overview", "Fraud queue", "Investigate"], key="page")
    st.caption("XGBoost + merchant/city network features + GRU sequence embeddings, "
               "with a Claude agent that investigates flagged transactions.")
    st.caption(f"Demo data: {len(DEMO):,} transactions from 2019 "
               f"({int(DEMO.is_fraud.sum()):,} fraud), a year the model never saw.")

# ================================================================= OVERVIEW
if st.session_state.page == "Overview":
    st.title("Agentic Fraud Detection")
    st.write("A fraud model ranks card transactions by risk; an AI agent investigates the flagged ones "
             "like an analyst and writes a case report.")

    res = pd.read_csv(tools.DATA / "results.csv")
    final = res[res.model == "graph_nolabel_emb"].iloc[0]
    base = res[res.model == "baseline"].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud caught by reviewing the top 1%", f"{final['recall@1%']:.0%}",
              f"{(final['recall@1%'] - base['recall@1%']) * 100:+.0f} pts vs baseline")
    c2.metric("PR-AUC (2019 test year)", f"{final['PR-AUC']:.3f}", f"baseline {base['PR-AUC']:.3f}")
    c3.metric("Training data", "24.4M transactions", "1991–2020, 0.12% fraud")

    st.subheader("Results on the held-out 2019 test year")
    nice = res.rename(columns={"model": "Model"}).copy()
    nice["Model"] = nice["Model"].map({
        "baseline": "Baseline (transaction + card features)",
        "graph_nolabel": "+ merchant/city network features",
        "graph_nolabel_emb": "+ GRU sequence embeddings (final)",
    })
    st.dataframe(nice, hide_index=True, width="stretch")
    st.bar_chart(nice.set_index("Model")[["recall@0.1%", "recall@0.5%", "recall@1%"]], stack=False,
                 y_label="share of all fraud caught")

    st.subheader("How it works")
    st.markdown(
        "1. **Features** from 24M transactions: card velocity, how unusual the amount is, first-time merchants, "
        "and activity at the merchant and city (e.g. surges of new cards).\n"
        "2. **Sequence model** (GRU) reads each card's last 20 transactions and produces an embedding "
        "of its normal behaviour.\n"
        "3. **XGBoost** combines everything into a fraud score. Trained on 2000–2017, tuned on 2018, "
        "tested once on 2019.\n"
        "4. **Agent** (Claude) uses three tools: score and reasons, card history, merchant context. "
        "It writes a verdict with evidence and a recommended action."
    )

# ================================================================= FRAUD QUEUE
elif st.session_state.page == "Fraud queue":
    st.title("Fraud queue")
    st.write("The riskiest 2019 transactions, as a fraud team would see them each morning.")

    q = queue_table()
    f1, f2, f3 = st.columns([1, 1, 2])
    min_score = f1.slider("Minimum score", 0.0, 1.0, 0.5, 0.05)
    one_per_place = f2.toggle("One per place", value=True,
                              help="Show only the riskiest transaction from each city, for variety")
    search = f3.text_input("Filter by place", placeholder="Rome, ONLINE, Houston…")

    view = q[q.score >= min_score]
    if search:
        view = view[view.place.str.contains(search, case=False)]
    if one_per_place:
        view = view.drop_duplicates("place")
    st.caption(f"{len(view):,} transactions")

    shown = view.head(200).drop(columns="is_fraud")
    event = st.dataframe(
        shown, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=1, format="%.3f"),
                       "amount": st.column_config.NumberColumn(format="$%.2f"),
                       "tx_id": st.column_config.NumberColumn(format="%d")},
    )
    rows = event.selection.rows if event and event.selection else []
    if rows:
        tx = int(shown.iloc[rows[0]].tx_id)
        st.button(f"Investigate transaction {tx} →", type="primary", on_click=go_investigate, args=(tx,))
    else:
        st.caption("Click a row to investigate it.")

# ================================================================= INVESTIGATE
else:
    st.title("Investigate a transaction")
    q = queue_table()
    options = q.tx_id.head(300).tolist()
    if st.session_state.tx not in options:
        options = [st.session_state.tx] + options
    tx = st.selectbox("Transaction", options, index=options.index(st.session_state.tx),
                      format_func=lambda t: f"{t}  ·  score {DEMO.at[t, 'score']:.3f}  ·  "
                                            f"${DEMO.at[t, 'amount']:,.2f}  ·  {place(DEMO.loc[t])}")
    st.session_state.tx = int(tx)

    exp = tools.score_and_explain(tx)
    hist = tools.get_card_history(tx)
    merch = tools.get_merchant_context(tx)
    t = exp["transaction"]

    # ---- score + transaction
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraud score", f"{exp['score']:.3f}", exp["risk_level"].upper(), delta_color="off")
    c2.metric("Amount", f"${t['amount']:,.2f}")
    c3.metric("Place", "ONLINE" if t["merchant_city"] == "ONLINE" else f"{t['merchant_city']}, {t['merchant_state']}")
    c4.metric("Time", t["ts"][:16])

    left, right = st.columns(2)
    with left:
        st.subheader("Why the model flagged it")
        reasons = pd.DataFrame(exp["top_reasons"])
        reasons["signed"] = [s if e == "raises risk" else -s for s, e in zip(reasons.strength, reasons.effect)]
        st.dataframe(reasons[["meaning", "value", "effect", "strength"]], hide_index=True,
                     width="stretch",
                     column_config={"strength": st.column_config.ProgressColumn(
                         "strength", min_value=0, max_value=float(reasons.strength.max()), format="%.2f")})

        st.subheader("Merchant and city, last 30 days")
        m, c = merch["merchant"], merch["city"]
        st.dataframe(pd.DataFrame({
            "": ["transactions (30d)", "new cards (7d)", "share from new cards (30d)"],
            "this merchant": [m["transactions_30d"], m["new_cards_7d"], m["share_new_cards_30d"]],
            "this city": [c["transactions_30d"], c["new_cards_7d"], c["share_new_cards_30d"]],
        }), hide_index=True, width="stretch")

    with right:
        st.subheader("Card's normal habits")
        b = hist.get("baseline")
        if not b or "note" in b:
            st.info((b or {}).get("note", "No earlier transactions for this card."))
        else:
            b1, b2, b3 = st.columns(3)
            b1.metric("Usual amount (median)", f"${b['median_amount']:,.2f}")
            b2.metric("This vs usual", f"{b['this_amount_vs_median']:.1f}×" if b["this_amount_vs_median"] else "—")
            b3.metric("Online share", f"{b['share_online']:.0%}")
            st.caption(f"Baseline {b['period']} ({b['n_transactions']} transactions, ending 24h before). "
                       f"Usual places: {', '.join(b['usual_cities'])}. "
                       f"Seen this city before: {'yes' if b['this_city_seen_in_baseline'] else 'no'}.")

        recent = hist.get("last_24h") or {}
        st.subheader("Last 24 hours")
        if recent.get("transactions"):
            st.dataframe(pd.DataFrame(recent["transactions"]), hide_index=True, width="stretch")
        else:
            st.caption("No other transactions in the last 24 hours.")
        jumps = recent.get("in_person_location_changes") or []
        if jumps:
            st.warning("In-person location changes: " + "; ".join(
                f"{j['from']} → {j['to']} in {j['minutes_apart']:.0f} min" for j in jumps))

    # ---- the agent
    st.divider()
    st.subheader("🤖 AI analyst")
    left_runs = MAX_AGENT_RUNS - st.session_state.agent_runs
    if not HAS_KEY:
        st.info("The agent needs an ANTHROPIC_API_KEY (set it in .env locally, or as a Space secret).")
    else:
        ask = st.button("Ask the agent to investigate", type="primary", disabled=left_runs <= 0)
        if ask:
            with st.spinner("The agent is checking the score, the card's history and the merchant…"):
                try:
                    result = run_agent(tx)
                    st.session_state.agent_runs += 1
                    st.session_state[f"report_{tx}"] = result
                except Exception as e:
                    st.error(f"The agent couldn't finish: {e}")
        st.caption(f"{MAX_AGENT_RUNS - st.session_state.agent_runs} investigations left this session. "
                   "Repeated transactions are served from cache.")

    result = st.session_state.get(f"report_{tx}")
    if result:
        v = result.get("verdict") or {}
        color = {"Likely fraud": "red", "Possibly fraud": "orange", "Likely legitimate": "green"}.get(v.get("verdict"), "gray")
        if v:
            st.markdown(f"### :{color}[{v['verdict']}] · confidence {v['confidence']}")
        st.markdown(result["report"])
        with st.expander("What the agent did"):
            for step in result["trace"]:
                st.markdown(f"**{step['tool']}** `{step['input'] if step['tool'] != 'submit_verdict' else '…'}`")
            u = result.get("usage", {})
            st.caption(f"{u.get('api_calls')} API calls · {u.get('input_tokens')} in / "
                       f"{u.get('output_tokens')} out tokens · {u.get('seconds')}s · {result.get('model')}")

        with st.expander("Reveal the true label"):
            st.write("**This transaction was fraud.**" if DEMO.at[tx, "is_fraud"] == 1
                     else "**This transaction was legitimate.**")
            st.caption("Neither the model nor the agent saw this label.")
