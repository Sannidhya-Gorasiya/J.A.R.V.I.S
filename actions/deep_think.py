"""
deep_think — a stronger brain for the hard questions.

The Live voice model is tuned for speed. For anything that needs real
reasoning — multi-step maths, debugging, a plan with trade-offs, a careful
comparison, a long explanation — it hands the problem here, and a thinking
model works it through with the user's memory as context.

Model: "deep_think_model" in config/api_keys.json overrides the default
(gemini-pro-latest, then gemini-3.1-pro-preview). If none answers, it falls
back to core.gemini's SMART ladder.
"""
from __future__ import annotations

from core import gemini

# Tried in order; "-latest" follows Google's newest Pro model automatically.
# Pro models need a paid quota; the newest Flash with thinking is the rung
# that answers on a free key.
_MODELS = ("gemini-pro-latest", "gemini-3.1-pro-preview", "gemini-3.8-flash")


def _models() -> list[str]:
    try:
        from memory.config_manager import load_api_keys
        chosen = (load_api_keys().get("deep_think_model") or "").strip()
    except Exception:
        chosen = ""
    return ([chosen] if chosen else []) + [m for m in _MODELS if m != chosen]


def deep_think(parameters: dict, player=None) -> str:
    question = str(parameters.get("question", "") or "").strip()
    if not question:
        return "No question given."
    context = str(parameters.get("context", "") or "").strip()
    use_web = str(parameters.get("use_web", "")).lower() in ("true", "1", "yes")

    try:
        from memory.memory_manager import format_memory_for_prompt, load_memory
        mem = format_memory_for_prompt(load_memory())
    except Exception:
        mem = ""

    prompt = (
        "You are the reasoning core of a personal AI assistant. Think the "
        "problem through carefully and completely, check your work, then give "
        "the answer.\n"
        "Output format: first a line 'ANSWER:' with the conclusion in 1-3 "
        "sentences suitable for speaking aloud, then 'DETAILS:' with the full "
        "working, steps, code or data.\n\n"
        + (f"{mem}\n" if mem else "")
        + (f"[CONTEXT]\n{context}\n\n" if context else "")
        + f"[PROBLEM]\n{question}"
    )

    from google.genai import types
    cfg_kwargs = {"thinking_config": types.ThinkingConfig(thinking_budget=-1)}
    if use_web:
        cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    try:
        config = types.GenerateContentConfig(**cfg_kwargs)
    except Exception:
        config = None

    text = ""
    cl = gemini.client(timeout_ms=180_000)      # keep a reference: a temporary client closes mid-call
    for model in _models():
        if gemini._cooling(model):
            continue                              # out of quota recently — don't pay the round trip
        try:
            resp = cl.models.generate_content(model=model, contents=prompt, config=config)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                print(f"[DeepThink] answered by {model}")
                break
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                gemini._cool(model)
            print(f"[DeepThink] {model}: {str(e)[:140]}")
    if not text:
        # Last resort: the shared SMART ladder.
        resp = gemini.call(prompt, tier=gemini.SMART, timeout_ms=120_000)
        text = (getattr(resp, "text", None) or "").strip() if resp is not None else ""
    if not text:
        return "The reasoning model did not answer. Try again, or answer it directly."

    if player is not None and len(text) > 300:
        try:
            player.show_content(f"DEEP THINK — {question[:36]}", text)
        except Exception:
            pass
    return text + ("\n\n(The full working is on screen.)" if len(text) > 300 else "")


TOOL = {
    "name": "deep_think",
    "description": (
        "Hand a hard problem to a much stronger reasoning model. Use it whenever "
        "the answer needs real thought rather than recall: multi-step maths or "
        "logic, debugging or designing code, plans and schedules with "
        "constraints, comparisons and decisions with trade-offs, analysing data "
        "or a long text, tricky factual questions. Pass everything relevant in "
        "question/context. Speak the ANSWER part in your own words; the full "
        "working is shown on screen. Set use_web=true when current facts matter. "
        "It takes 10-60 seconds, so say one short sentence first."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "question": {"type": "STRING",  "description": "The full problem, stated completely"},
            "context":  {"type": "STRING",  "description": "Any extra material: data, code, earlier results, constraints"},
            "use_web":  {"type": "BOOLEAN", "description": "true to let it search the web for current information"},
        },
        "required": ["question"],
    },
    "handler": deep_think,
}
