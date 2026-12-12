"""
free_research.py - a FREE research agent that can run for hours.
Uses: Google Gemini (free tier) for thinking + Tavily (free plan) for web search.

How it works:
  1. PLAN     - breaks your topic into sub-questions (saved to state.json)
  2. RESEARCH - loops: searches the web for one question, Gemini writes notes
  3. REVIEW   - every N steps, looks for gaps and adds new questions
  4. REPORT   - when the time/step limita is hit, writes report.md

If it stops, run it again - it resumes from state.json.

Local setup:
  pip install -r requirements.txt
  export GEMINI_API_KEY="..."
  export TAVILY_API_KEY="..."
  python free_research.py "Your research topic"
"""

import json
import os
import sys
import time

from google import genai
from google.genai import types
from tavily import TavilyClient

# ---------------- CONFIG (can be overridden with environment variables) ----------------
MAX_HOURS = float(os.getenv("MAX_HOURS", "5.5"))      # GitHub kills jobs at 6h, so 5.5
MAX_STEPS = int(os.getenv("MAX_STEPS", "80"))         # 1 Tavily credit per step
REVIEW_EVERY = int(os.getenv("REVIEW_EVERY", "10"))   # gap review every N steps
PAUSE_SECONDS = int(os.getenv("PAUSE_SECONDS", "180"))  # 3 min x 80 steps ~ 4-5 hours
# Models to try, in order. If one isn't available to your key, the next is used.
# Set GEMINI_MODEL to force a specific one.
MODELS = [os.getenv("GEMINI_MODEL")] if os.getenv("GEMINI_MODEL") else [
    "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
STATE_FILE = "state.json"
REPORT_FILE = "report.md"
# ----------------------------------------------------------------------------------------

gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def load_state(topic):
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            print("Resuming from saved state...")
            return json.load(f)
    return {"topic": topic, "queue": [], "done": [], "notes": [],
            "steps": 0, "started": time.time()}


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)  # atomic write - a crash can't corrupt it


def ask(prompt, want_json=False):
    """Call Gemini with retries (the free tier returns 429 when you go too fast)."""
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if want_json else "text/plain")
    for attempt in range(6):
        if not MODELS:
            raise SystemExit("No working Gemini model. Check the model names / API key.")
        model = MODELS[0]
        try:
            resp = gemini.models.generate_content(model=model, contents=prompt, config=config)
            text = resp.text or ""
            return json.loads(text) if want_json else text
        except json.JSONDecodeError:
            print("  bad JSON from model, retrying")
        except Exception as e:
            msg = str(e)
            if "404" in msg or "NOT_FOUND" in msg:
                print(f"  model {model} not available, trying next model")
                MODELS.pop(0)
                continue
            if "API key" in msg or "PERMISSION_DENIED" in msg or "401" in msg or "403" in msg:
                raise SystemExit(f"API key problem - check the GEMINI_API_KEY secret: {msg}")
            wait = 60 * (attempt + 1)
            print(f"  Gemini error ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("Gemini failed 6 times in a row")


def web_search(question):
    """One basic Tavily search = 1 free credit."""
    res = tavily.search(query=question, search_depth="basic", max_results=5)
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "content": r.get("content", "")} for r in res.get("results", [])]


def plan(state):
    print("Planning sub-questions...")
    questions = ask(f"""Break this research topic into 15-20 specific, searchable
sub-questions that together cover it thoroughly.
Topic: {state['topic']}
Reply with a JSON array of strings.""", want_json=True)
    state["queue"] = [q for q in questions if isinstance(q, str)]
    save_state(state)


def research(state, question):
    results = web_search(question)
    sources_text = "\n\n".join(
        f"[{i+1}] {r['title']} ({r['url']})\n{r['content']}" for i, r in enumerate(results))
    data = ask(f"""Overall topic: {state['topic']}
Sub-question: {question}

Web search results:
{sources_text}

Using ONLY these results, reply with JSON:
{{"summary": "key findings in 5-10 sentences with specific facts/numbers",
  "sources": ["urls you actually used"],
  "follow_ups": ["at most 2 important new questions, or empty"]}}""", want_json=True)
    state["notes"].append({"question": question,
                           "summary": data.get("summary", ""),
                           "sources": data.get("sources", [])})
    known = set(state["queue"]) | set(state["done"])
    for q in data.get("follow_ups", [])[:2]:
        if isinstance(q, str) and q not in known:
            state["queue"].append(q)


def review(state):
    print("Reviewing for gaps...")
    digest = "\n".join(f"- {n['question']}: {n['summary'][:300]}" for n in state["notes"])
    new_qs = ask(f"""Topic: {state['topic']}
Notes so far:
{digest}

Still in queue: {state['queue']}

Find important gaps or contradictions. Reply with a JSON array of up to 5 NEW
questions not already covered or queued (empty array if none).""", want_json=True)
    for q in new_qs or []:
        if isinstance(q, str) and q not in state["queue"] and q not in state["done"]:
            state["queue"].insert(0, q)  # gaps go to the front


def write_report(state):
    print("Writing final report...")
    notes = "\n\n".join(
        f"### {n['question']}\n{n['summary']}\nSources: {', '.join(n['sources'])}"
        for n in state["notes"])
    report = ask(f"""Write a thorough, well-organised research report in Markdown on:
{state['topic']}

Use ONLY these research notes. Cite source URLs inline. Point out where sources
disagree and what is still uncertain. End with a Sources list.

{notes}""")
    with open(REPORT_FILE, "w") as f:
        f.write(report)
    print(f"Done! Report saved to {REPORT_FILE}")


def main():
    topic = " ".join(sys.argv[1:]) or os.getenv("TOPIC", "")
    if not topic and not os.path.exists(STATE_FILE):
        print('Usage: python free_research.py "your topic"')
        sys.exit(1)
    state = load_state(topic)
    if not state["queue"] and not state["done"]:
        plan(state)

    deadline = state["started"] + MAX_HOURS * 3600
    while state["queue"] and state["steps"] < MAX_STEPS and time.time() < deadline:
        question = state["queue"].pop(0)
        state["steps"] += 1
        hrs = (time.time() - state["started"]) / 3600
        print(f"[step {state['steps']} | {hrs:.1f}h | {len(state['queue'])} queued] {question}",
              flush=True)
        try:
            research(state, question)
            state["done"].append(question)
        except Exception as e:
            print(f"  failed: {e}")
            state["queue"].append(question)  # try again later
        if state["steps"] % REVIEW_EVERY == 0:
            review(state)
        save_state(state)  # checkpoint after every step
        if time.time() + PAUSE_SECONDS < deadline:
            time.sleep(PAUSE_SECONDS)

    write_report(state)


if __name__ == "__main__":
    main()
