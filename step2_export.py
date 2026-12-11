"""
step2_export.py - builds the small app_data/ folder.
Run from the fraud_detection folder:  python step2_export.py
"""
import os, json, shutil
import duckdb, pandas as pd, xgboost as xgb

con = duckdb.connect()
os.makedirs("app_data", exist_ok=True)

FEATURES = ["amount","log_amount","is_refund","hour","dow","is_online","is_chip","has_error","mcc",
            "card_tx_1h","card_tx_24h","card_amt_24h","card_tx_7d","secs_since_prev",
            "card_avg_amt","card_std_amt","amt_zscore",
            "new_merchant","new_mcc","state_changed","card_tx_number"]
GRAPH_NOLABEL = ["m_tx_30d","m_new_cards_7d","m_new_share_30d",
                 "c_tx_30d","c_new_cards_7d","c_new_share_30d"]
SEQ = [f"e{i}" for i in range(32)] + ["surprise_num", "surprise_mcc"]
ALL_FEATS = FEATURES + GRAPH_NOLABEL + SEQ
MODEL_FILE = "data/processed/xgb_graph_nolabel_emb.json"

# 1) demo sample: ALL 2019 frauds + ~30k random normal 2019 transactions
print("building demo sample...")
demo = con.sql(f"""
    SELECT f.tx_id, f.user_id, f.card_id, f.ts, f.is_fraud,
           t.merchant_id, t.merchant_city, t.merchant_state, t.use_chip, t.errors,
           {", ".join("f." + c for c in ALL_FEATS)}
    FROM 'data/processed/features_v3.parquet' f
    JOIN 'data/processed/tx_split.parquet' t USING (tx_id)
    WHERE f.split = 'test' AND (f.is_fraud = 1 OR hash(f.tx_id) % 57 = 0)
""").df()

# 2) score every demo transaction with the final model
booster = xgb.Booster()
booster.load_model(MODEL_FILE)
demo["score"] = booster.predict(xgb.DMatrix(demo[ALL_FEATS]))
demo.to_parquet("app_data/demo_transactions.parquet", index=False)

# 3) card history: the 30 transactions before each demo transaction (no is_fraud column)
print("building card history...")
con.register("demo_keys", demo[["tx_id", "user_id", "card_id"]])
hist = con.sql("""
    SELECT DISTINCT t.tx_id, t.user_id, t.card_id, t.ts, t.amount, t.merchant_id,
           t.merchant_city, t.merchant_state, t.mcc, t.use_chip, t.errors
    FROM 'data/processed/tx_split.parquet' t
    JOIN demo_keys d
      ON t.user_id = d.user_id AND t.card_id = d.card_id
     AND t.tx_id BETWEEN d.tx_id - 30 AND d.tx_id
    ORDER BY t.tx_id
""").df()
hist.to_parquet("app_data/card_history.parquet", index=False)

# 4) model, feature list, results table
shutil.copy(MODEL_FILE, "app_data/model.json")
json.dump(ALL_FEATS, open("app_data/features.json", "w"))
pd.DataFrame([
    {"model": "baseline",          "PR-AUC": 0.074, "ROC-AUC": 0.926, "recall@0.1%": 0.133, "recall@0.5%": 0.326, "recall@1%": 0.420},
    {"model": "graph_nolabel",     "PR-AUC": 0.665, "ROC-AUC": 0.998, "recall@0.1%": 0.572, "recall@0.5%": 0.866, "recall@1%": 0.931},
    {"model": "graph_nolabel_emb", "PR-AUC": 0.698, "ROC-AUC": 0.998, "recall@0.1%": 0.602, "recall@0.5%": 0.883, "recall@1%": 0.942},
]).to_csv("app_data/results.csv", index=False)

print(f"\ndemo: {len(demo):,} rows ({int(demo.is_fraud.sum()):,} fraud) | history: {len(hist):,} rows")
for f in sorted(os.listdir("app_data")):
    print(f"  {f:28s} {os.path.getsize('app_data/' + f) / 1e6:6.1f} MB")