"""
step2_test.py - checks that tools.py works on your real app_data/.
Run after step2_export.py:  python step2_test.py
"""
import json
import tools

queue = tools.get_fraud_queue(5)
print("Top of the fraud queue:")
for q in queue:
    print(" ", q)

tx = queue[0]["tx_id"]
print("\nscore_and_explain:")
print(json.dumps(tools.score_and_explain(tx), indent=2))

print("\ncard history summary:")
print(json.dumps(tools.get_card_history(tx)["summary"], indent=2))

print("\nmerchant context:")
print(json.dumps(tools.get_merchant_context(tx), indent=2))