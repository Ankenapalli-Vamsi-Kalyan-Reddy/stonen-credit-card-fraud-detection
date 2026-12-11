"""
agent.py - an AI fraud analyst (Claude) that investigates one transaction.

It gets 3 investigation tools from tools.py, decides which to call, reads the results,
and finishes by calling submit_verdict with a structured verdict. The markdown report
is rendered from that structure, so the app and the evaluation script read the same fields.

Run from the fraud_detection folder:
    python agent.py                  # investigates the riskiest transaction
    python agent.py 22140230         # investigates a specific transaction
    python agent.py 22140230 --json  # prints the full result (verdict, trace, usage) as JSON
"""
import json
import os
import sys
import time

import anthropic
from dotenv import load_dotenv

import tools

load_dotenv()                                            # reads ANTHROPIC_API_KEY from .env
MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")
client = anthropic.Anthropic()                           # uses ANTHROPIC_API_KEY automatically

VERDICTS = ["Likely fraud", "Possibly fraud", "Likely legitimate"]
CONFIDENCE = ["High", "Medium", "Low"]
ACTIONS = ["block and contact customer", "hold and verify with customer", "allow and monitor"]

# ---------------------------------------------------------------- the tools Claude may use
TOOLS = [
    {
        "name": "score_and_explain",
        "description": "Fraud model score (0-1) for a transaction, its details, and the top features "
                       "that raised or lowered the score. Call this first.",
        "input_schema": {"type": "object",
                         "properties": {"tx_id": {"type": "integer"}},
                         "required": ["tx_id"]},
    },
    {
        "name": "get_card_history",
        "description": "The card's history strictly before this transaction. 'baseline' = the card's usual "
                       "habits from the 90 days ending 24h before it (median amount, online share, usual "
                       "states/cities, whether this place/merchant was seen before). 'last_24h' = recent "
                       "activity with minutes before this transaction and in-person location changes with "
                       "minutes apart. Also the last n transactions.",
        "input_schema": {"type": "object",
                         "properties": {"tx_id": {"type": "integer"},
                                        "n": {"type": "integer", "description": "how many past transactions (default 20)"}},
                         "required": ["tx_id"]},
    },
    {
        "name": "get_merchant_context",
        "description": "Recent activity at this transaction's merchant and city: transaction volume and "
                       "how many new (first-time) cards appeared there lately.",
        "input_schema": {"type": "object",
                         "properties": {"tx_id": {"type": "integer"}},
                         "required": ["tx_id"]},
    },
    {
        "name": "submit_verdict",
        "description": "Submit your final case report. Call this exactly once, last, after investigating.",
        "input_schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": VERDICTS},
                "confidence": {"type": "string", "enum": CONFIDENCE},
                "recommended_action": {"type": "string", "enum": ACTIONS},
                "summary": {"type": "string", "description": "one sentence a reviewer reads first"},
                "key_evidence": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5,
                                 "description": "3-5 bullets, each citing a number from the tools"},
                "doesnt_fit": {"type": "array", "items": {"type": "string"},
                               "description": "evidence that argues the other way; empty list if none"},
            },
            "required": ["verdict", "confidence", "recommended_action", "summary", "key_evidence", "doesnt_fit"],
        },
    },
]

FUNCS = {
    "score_and_explain":    lambda a: tools.score_and_explain(a["tx_id"]),
    "get_card_history":     lambda a: tools.get_card_history(a["tx_id"], a.get("n", 20)),
    "get_merchant_context": lambda a: tools.get_merchant_context(a["tx_id"]),
}

SYSTEM = """You are a careful fraud analyst at a bank.
You investigate one card transaction using your tools, then submit a case report with submit_verdict.

Rules:
- Always call score_and_explain first, then check the card history and the merchant context.
- Base every claim on tool results. Quote the actual numbers. Do not invent facts.
- The model score is strong evidence but not the final word: say whether the card history and
  merchant context support it or contradict it.
- Judge what is "normal" for the card from the baseline only. Activity in the last 24h is what
  you are investigating, not evidence of normal behaviour.
- Treat in-person location changes that are physically impossible in the minutes available
  as strong evidence; if the baseline is missing or thin, say so and lower your confidence.
- You do NOT know whether the transaction was really fraud. Never claim certainty.
- Finish by calling submit_verdict. Do not write the report as plain text.
"""


def validate(v):
    """Return a list of problems with a submitted verdict (empty list = valid)."""
    problems = []
    for field, allowed in [("verdict", VERDICTS), ("confidence", CONFIDENCE), ("recommended_action", ACTIONS)]:
        if v.get(field) not in allowed:
            problems.append(f"{field} must be one of {allowed}, got {v.get(field)!r}")
    ev = v.get("key_evidence")
    if not isinstance(ev, list) or not 3 <= len(ev) <= 5:
        problems.append("key_evidence must be a list of 3 to 5 strings")
    if not isinstance(v.get("doesnt_fit"), list):
        problems.append("doesnt_fit must be a list (empty if nothing)")
    if not v.get("summary"):
        problems.append("summary is required")
    return problems


def render_report(v):
    """Markdown report built from the structured verdict."""
    lines = [f"**Verdict:** {v['verdict']}",
             f"**Confidence:** {v['confidence']}",
             "",
             v["summary"],
             "",
             "**Key evidence:**"]
    lines += [f"- {e}" for e in v["key_evidence"]]
    lines += ["", "**What doesn't fit:**"]
    lines += [f"- {d}" for d in v["doesnt_fit"]] or ["- Nothing notable"]
    lines += ["", f"**Recommended action:** {v['recommended_action'].capitalize()}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- the agent loop
def investigate(tx_id, max_steps=8, model=None):
    """
    Let Claude investigate one transaction.
    Returns {tx_id, model, verdict, report, trace, usage}. verdict is None if the agent never submitted.
    """
    model = model or MODEL
    messages = [{"role": "user", "content": f"Investigate transaction {int(tx_id)}."}]
    trace = []
    usage = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}
    t0 = time.perf_counter()
    force_submit = False

    def done(verdict, report):
        usage["seconds"] = round(time.perf_counter() - t0, 2)
        return {"tx_id": int(tx_id), "model": model, "verdict": verdict, "report": report,
                "trace": trace, "usage": usage}

    for _ in range(max_steps):
        kwargs = {"tool_choice": {"type": "tool", "name": "submit_verdict"}} if force_submit else {}
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM,
                                      tools=TOOLS, messages=messages, **kwargs)
        usage["api_calls"] += 1
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        messages.append({"role": "assistant", "content": resp.content})

        # Claude stopped without submitting -> ask once more, this time forcing submit_verdict
        if resp.stop_reason != "tool_use":
            force_submit = True
            messages.append({"role": "user", "content": "Submit your report now with submit_verdict."})
            continue

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue

            if block.name == "submit_verdict":
                problems = validate(block.input)
                if not problems:
                    trace.append({"tool": "submit_verdict", "input": block.input, "output": "accepted"})
                    return done(block.input, render_report(block.input))
                output, is_error = {"error": "Fix and resubmit: " + "; ".join(problems)}, True
            elif block.name in FUNCS:
                try:
                    output, is_error = FUNCS[block.name](block.input), False
                except Exception as e:                  # e.g. unknown tx_id
                    output, is_error = {"error": str(e)}, True
            else:
                output, is_error = {"error": f"unknown tool {block.name}"}, True

            trace.append({"tool": block.name, "input": block.input, "output": output})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(output, default=str), "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return done(None, "Stopped: the agent took too many steps without submitting a verdict.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    tx = int(args[0]) if args else tools.get_fraud_queue(1)[0]["tx_id"]

    if not as_json:
        print(f"Investigating transaction {tx} with {MODEL}...\n")
    result = investigate(tx)

    if as_json:
        print(json.dumps(result, indent=2, default=str))
    else:
        for t in result["trace"]:
            print(f"  called {t['tool']}({t['input'] if t['tool'] != 'submit_verdict' else '...'})")
        print("\n" + result["report"])
        u = result["usage"]
        print(f"\n[{u['api_calls']} API calls, {u['input_tokens']} in / {u['output_tokens']} out tokens, "
              f"{u['seconds']}s]")