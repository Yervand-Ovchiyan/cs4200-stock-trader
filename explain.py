"""
explain.py

Stage 9. Hands the finished plan to the LLM and gets a paragraph back.

Every number in the prompt was computed by our code and is already
formatted. The LLM is told to copy figures exactly and never calculate,
and the prompt is returned alongside the paragraph so a reader can
check that nothing was invented. As an extra guard, any number in the
reply that does not appear in the prompt is listed under the paragraph.
"""

import re

import llm_client


def _facts(context):
    """The fact sheet: every figure the paragraph may use, pre-formatted."""
    picks = context.get("picks", [])
    trades = context.get("trades", [])

    lines = [
        f"Decision date: {context.get('as_of', '-')}",
        f"Cash available: ${context.get('cash', 0):,.2f}",
        f"Fee per trade: ${context.get('fee', 0):,.2f}",
        f"Number of trades: {len(trades)}",
        f"Total fees: ${context.get('total_fee', 0):,.2f}",
        f"Model: {context.get('model_note', '-')}",
        "",
        "Picks:",
    ]
    if not picks:
        lines.append("- none")
    for p in picks:
        reason = p.get("reason") or "no headline summary"
        lines.append(
            f"- {p['ticker']}: buy {p['shares']} shares at ${p['price']:,.2f} "
            f"(${p['dollars']:,.2f}); predicted 20-day return "
            f"{p['pred_return'] * 100:+.2f}%; news sentiment "
            f"{p['sentiment']:+.2f} ({reason})")
    lines.append("")
    lines.append("Trade sequence:")
    lines.extend(f"{i}. {t}" for i, t in enumerate(trades, 1))
    if not trades:
        lines.append("- none")
    return "\n".join(lines)


def build_prompt(context):
    return (
        "You write a short plain-English summary of a stock trading plan "
        "for a reader who is not a finance expert.\n\n"
        "FACTS (computed by the program, already correct):\n"
        f"{_facts(context)}\n\n"
        "Rules:\n"
        "- Write one paragraph of 4 to 7 sentences.\n"
        "- Use only the facts above. Copy any number exactly as written. "
        "Do not calculate, round, add up or estimate anything, and do not "
        "introduce any number that is not in the facts.\n"
        "- Explain which stocks were picked and why (predicted return and "
        "news tone), how the trades get there, and what it costs in fees.\n"
        "- Mention the model's test accuracy honestly, including if it is "
        "close to chance.\n"
        "- No investment advice, no predictions beyond the facts."
    )


_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _norm(n):
    return n.replace(",", "").rstrip(".")


def invented_numbers(paragraph, prompt):
    """Numbers in the paragraph that never appear in the prompt."""
    allowed = {_norm(n) for n in _NUM.findall(prompt)}
    found = [_norm(n) for n in _NUM.findall(paragraph)]
    return sorted({n for n in found if n and n not in allowed})


def offline_paragraph(context):
    picks = context.get("picks", [])
    names = ", ".join(f"{p['shares']} {p['ticker']}" for p in picks) or "nothing"
    n_trades = len(context.get("trades", []))
    return (
        f"As of {context.get('as_of', '-')}, the plan puts "
        f"${context.get('cash', 0):,.2f} into {len(picks)} positions: {names}. "
        f"Getting there takes {n_trades} trades at "
        f"${context.get('fee', 0):,.2f} each, "
        f"${context.get('total_fee', 0):,.2f} in fees total. "
        f"{context.get('model_note', '')}"
    ).strip()


def explain(context, use_llm=True, api_key=None):
    """See partner_api.explain_plan. Returns (paragraph, raw_prompt)."""
    prompt = build_prompt(context)
    key = llm_client.get_key(api_key)

    if not use_llm:
        return (offline_paragraph(context),
                "(LLM is off, so the paragraph above was assembled by string "
                "formatting. With the LLM on, this prompt is sent:)\n\n"
                + prompt)
    if not key:
        return (offline_paragraph(context),
                "(No GEMINI_API_KEY is set, so the LLM was skipped and the "
                "paragraph was assembled by string formatting. With a key, "
                "this prompt is sent:)\n\n" + prompt)

    try:
        paragraph = llm_client.chat(prompt, key, temperature=0.3,
                                    max_tokens=600).strip()
    except llm_client.LLMError as e:
        return (offline_paragraph(context),
                f"(The LLM call failed: {e}. Fell back to the offline "
                f"paragraph. This is the prompt that was sent:)\n\n" + prompt)

    extra = invented_numbers(paragraph, prompt)
    if extra:
        paragraph += ("\n\n[Check: these numbers in the paragraph do not "
                      "appear in the prompt: " + ", ".join(extra) + "]")
    return paragraph, prompt
