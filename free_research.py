#!/usr/bin/env python3
"""
free_research.py - FREE app market research agent that can run for hours.

Uses two free services:
  - Google Gemini API (free tier)  -> plans, reads search results, writes the report
  - Tavily search API (free plan)  -> web search (1 credit per search)

How it works
  1. PLAN      Turns your app / market into 20-24 search queries that cover a fixed
               market-research checklist (market size, competitors, pricing, reviews,
               target users, marketing, gaps, risks).
  2. RESEARCH  For each query: web search -> AI extracts facts, competitor data and
               follow-up queries. Every web page gets a source id like [S12].
  3. REVIEW    Every few steps it checks which checklist sections are still thin
               and adds queries to fill the gaps (e.g. "competitors without prices").
  4. REPORT    Writes report.md: executive summary, market size, competitor table,
               pricing, user complaints, SWOT, opportunities, recommendations.
               Citations like [S4] are clickable and the source list is built by the
               code from real search results, so URLs are never made up.

Safety nets
  - Progress is saved after every step (state.json). Locally, run again to resume.
  - notes.md is rewritten after every step, so there are always results to read.
  - If one Gemini model hits its free limit, it switches to another Gemini model.
    If all are used up, it still writes a report from the notes collected so far.
  - Steps are spread evenly over MAX_HOURS, which also keeps it inside the
    free-tier rate limits.

Run locally:
  pip install -r requirements.txt
  export GEMINI_API_KEY="..."
  export TAVILY_API_KEY="..."
  python free_research.py "habit tracker app, global market"
"""

import json
import os
import re
import signal
import sys
import time
from datetime import datetime, timezone

try:
    from google import genai
    from google.genai import types
    from tavily import TavilyClient
except ImportError:  # pragma: no cover
    sys.exit("Missing packages. Run:  pip install -r requirements.txt")

try:
    sys.stdout.reconfigure(line_buffering=True)  # show log lines immediately
except Exception:
    pass


# =============================== SETTINGS ===============================
# Every setting can be overridden with an environment variable of the same
# name (the GitHub workflow sets MAX_HOURS, MAX_STEPS and GEMINI_MODEL).

def _env_num(name, default, lo, hi, cast=float):
    raw = (os.getenv(name) or "").strip()
    try:
        value = cast(float(raw)) if raw else default
    except ValueError:
        print(f"WARNING: {name}={raw!r} is not a number - using {default}")
        value = default
    return max(lo, min(hi, value))


ON_GITHUB = os.getenv("GITHUB_ACTIONS") == "true"
GITHUB_MAX_HOURS = 5.6          # GitHub kills jobs at 6 h; keep time to save results
REQUESTED_HOURS = _env_num("MAX_HOURS", 5.5, 0.05, 72)
MAX_HOURS = min(REQUESTED_HOURS, GITHUB_MAX_HOURS) if ON_GITHUB else REQUESTED_HOURS
MAX_STEPS = _env_num("MAX_STEPS", 100, 1, 500, int)        # 1 search per step
REVIEW_EVERY = _env_num("REVIEW_EVERY", 10, 3, 100, int)   # gap check every N steps
MIN_PAUSE = _env_num("MIN_PAUSE", 15, 0, 600, int)         # seconds between steps
MAX_PAUSE = 900
REPORT_RESERVE_MIN = _env_num("REPORT_RESERVE_MIN", 12, 1, 60)  # time kept for the report
RESULTS_PER_SEARCH = _env_num("RESULTS_PER_SEARCH", 5, 1, 10, int)
SEARCH_DEPTH = "advanced" if (os.getenv("TAVILY_DEPTH") or "").strip().lower() == "advanced" else "basic"
CREDITS_PER_SEARCH = 2 if SEARCH_DEPTH == "advanced" else 1
FORCED_MODEL = (os.getenv("GEMINI_MODEL") or "").strip()

# Used only if the model list can't be fetched. Normally the script asks Google
# which models your key can use and picks the newest Flash models automatically.
DEFAULT_MODELS = [
    "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-2.5-flash",
    "gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-flash-latest",
]
SKIP_MODEL_WORDS = ("live", "tts", "image", "audio", "embed", "robotics", "omni",
                    "computer-use", "native", "vision")

STATE_FILE = "state.json"
NOTES_FILE = "notes.md"
REPORT_FILE = "report.md"
STATE_VERSION = 2

# The market-research checklist. Every query belongs to one of these sections.
SECTIONS = {
    1: ("Market size and trends",
        "market size, revenue, number of users, growth rate, trends - with numbers and years"),
    2: ("Competitor apps",
        "the top 5-10 competing apps: names, key features, ratings, downloads"),
    3: ("Pricing and monetisation",
        "free / freemium / subscription / ads / in-app purchases, real price points"),
    4: ("User reviews and complaints",
        "what users love and hate, from App Store, Google Play and Reddit reviews"),
    5: ("Target users and pain points",
        "who the users are, demographics, needs, problems they want solved"),
    6: ("User acquisition and marketing",
        "how competitors get users: app store optimisation, ads, social media, partnerships"),
    7: ("Gaps and opportunities",
        "unmet needs and underserved user groups a new app could target"),
    8: ("Costs, risks and barriers",
        "cost and time to build, regulations, privacy rules, market saturation"),
}
CHECKLIST = "\n".join(f"{n}. {title}: {desc}" for n, (title, desc) in SECTIONS.items())

# Keyword hints to place a query in a section when the AI doesn't say.
SECTION_KEYWORDS = [
    (3, ("price", "pricing", "subscription", "freemium", "monetiz", "monetis",
         "in-app purchase", "revenue model", "premium", "how much does")),
    (4, ("review", "complain", "reddit", "rating", "feedback", "problems with", "issues with")),
    (6, ("marketing", "acquisition", "aso", "app store optimi", "advertis", "influencer",
         "growth strateg", "tiktok", "social media", "partnership")),
    (8, ("regulat", "risk", "cost to build", "development cost", "privacy", " law",
         "barrier", "saturat", "compliance")),
    (1, ("market size", "market share", "growth rate", "cagr", "trend", "industry",
         "statistics", "revenue", "forecast")),
    (2, ("competitor", "alternative", "best ", "top ", " vs ", "comparison", "compare")),
    (5, ("demographic", "target user", "audience", "who uses", "persona", "pain point",
         "user needs", "survey")),
    (7, ("gap", "opportunit", "unmet", "underserved", "niche", "missing feature")),
]

EMPTY_VALUES = {"", "unknown", "n/a", "na", "none", "null", "not mentioned", "not specified",
                "not available", "not found", "-", "--", "?"}
STOP_WORDS = {"what", "which", "with", "from", "that", "this", "have", "about", "their",
              "them", "they", "more", "most", "best", "apps", "does", "much", "many",
              "into", "your", "when", "where", "there", "than", "like"}

COMPETITOR_FIELDS = ["platforms", "pricing", "rating", "downloads", "key_features",
                     "strengths", "weaknesses"]


class ConfigError(Exception):
    """A problem the user must fix (missing / wrong API key, no topic)."""


class QuotaExhausted(Exception):
    """No Gemini model is left (all unavailable or out of free quota)."""


class SearchExhausted(Exception):
    """Tavily credits are used up."""


# =============================== HELPERS ================================

def short(err, limit=180):
    return " ".join(str(err).split())[:limit]


def clean_text(value, limit):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "; ".join(str(v) for v in value if v)
    text = " ".join(str(value).split())
    return "" if text.lower() in EMPTY_VALUES else text[:limit]


def norm_key(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


def md_cell(value, limit=120):
    return (clean_text(value, limit) or "-").replace("|", "/")


def sid_num(sid):
    try:
        return int(str(sid)[1:])
    except ValueError:
        return 10 ** 9


def norm_sid(value, valid):
    """Turn 'S3', '[S3]' or '3' into 'S3' - only if it's a real source id."""
    m = re.search(r"\d+", str(value or ""))
    sid = f"S{int(m.group(0))}" if m else ""
    return sid if sid in valid else ""


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def retry_delay(msg, default):
    m = (re.search(r"retry in ([\d.]+)\s*s", msg, re.I)
         or re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", msg))
    secs = float(m.group(1)) if m else default
    return int(min(max(secs, 5), 180)) + 2


def parse_json(text):
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.DOTALL)
        if m:
            return json.loads(m.group(1))  # raises JSONDecodeError (a ValueError) if broken
        raise ValueError("reply was not JSON")


def guess_section(question, default=7):
    low = f" {str(question).lower()} "
    for section, words in SECTION_KEYWORDS:
        if any(w in low for w in words):
            return section
    return default


def to_section(value, question, default=7):
    try:
        n = int(str(value).strip())
        if n in SECTIONS:
            return n
    except (TypeError, ValueError):
        pass
    return guess_section(question, default)


def excerpt(raw, question, limit=1800):
    """Pick the most useful lines from a full web page: lines that match the query
    and contain data (numbers, prices, percentages)."""
    if not raw:
        return ""
    words = {w for w in re.findall(r"[a-z0-9]{4,}", question.lower())
             if not w.isdigit() and w not in STOP_WORDS}
    picked, total = [], 0
    for line in str(raw).splitlines():
        line = " ".join(line.split())
        if len(line) < 40:
            continue
        low = line.lower()
        hits = sum(1 for w in words if w in low)
        has_data = bool(re.search(r"[$€£¥%]|\d", line))
        if hits >= 1 and (has_data or hits >= 2):
            picked.append(line[:400])
            total += len(picked[-1]) + 1
            if total >= limit:
                break
    return "\n".join(picked)[:limit]


# ============================ GEMINI (AI) ===============================

def model_rank(name):
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    version = float(m.group(1)) if m else 0.0
    stable = "preview" not in name and "exp" not in name
    return (version, stable)


def discover_models(client):
    """Ask Google which models this key can use; newest Flash models first."""
    if FORCED_MODEL:
        return [FORCED_MODEL]
    found = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").split("/")[-1]
            low = name.lower()
            if not name or "flash" not in low or any(w in low for w in SKIP_MODEL_WORDS):
                continue
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            found.append(name)
    except Exception as e:
        print(f"  (could not list Gemini models: {short(e)} - using the built-in list)")
    ranked = sorted(set(found), key=model_rank, reverse=True)
    return ranked or list(DEFAULT_MODELS)


class Gemini:
    """Gemini client with automatic model switching and free-tier quota handling.

    tier="smart": best Flash model first (planning, gap reviews, final report).
    tier="fast" : Flash-Lite first (reading search results - many small calls),
                  which saves the best model's free daily quota for the report.
    """

    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)
        self.ranked = discover_models(self.client)
        self.dead = set()      # unavailable / out of daily quota
        self.cooldown = {}     # model -> time until it may be used again
        self.server_errors = {}
        self.calls = 0
        self.used = {}
        self.counter = None    # dict with "llm_calls" to keep a running count

    def _tiered(self, models, tier):
        lite = [m for m in models if "lite" in m]
        full = [m for m in models if "lite" not in m]
        return lite + full if tier == "fast" else full + lite

    def order(self, tier):
        now = time.time()
        alive = [m for m in self.ranked if m not in self.dead]
        ready = [m for m in alive if self.cooldown.get(m, 0) <= now]
        cooling = [m for m in alive if m not in ready]
        return self._tiered(ready, tier) + self._tiered(cooling, tier)

    def ask(self, prompt, want_json=False, tier="smart", attempts=8):
        config = types.GenerateContentConfig(response_mime_type="application/json") if want_json else None
        tries, last = 0, "unknown error"
        while tries < attempts:
            models = self.order(tier)
            if not models:
                raise QuotaExhausted("no Gemini model left - all unavailable or out of free quota today")
            model = models[0]
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
                self.calls += 1
                self.used[model] = self.used.get(model, 0) + 1
                if self.counter is not None:
                    self.counter["llm_calls"] = self.counter.get("llm_calls", 0) + 1
                self.server_errors[model] = 0
                text = (getattr(resp, "text", None) or "").strip()
                if not text:
                    raise ValueError("empty reply")
                return parse_json(text) if want_json else text
            except ValueError as e:                      # empty reply or broken JSON
                tries += 1
                last = short(e)
                print(f"    unusable reply from {model} ({last}) - asking again")
                time.sleep(5)
            except Exception as e:
                msg, code, last = str(e), getattr(e, "code", None), short(e)
                if ("API key not valid" in msg or "API_KEY_INVALID" in msg
                        or code in (401, 403) or "PERMISSION_DENIED" in msg):
                    raise ConfigError("Gemini rejected the API key - check the GEMINI_API_KEY "
                                      f"secret.\n{short(e, 300)}")
                if code == 404 or "NOT_FOUND" in msg:
                    print(f"    model {model} is not available - switching model")
                    self.dead.add(model)
                elif code == 429 or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg or re.search(r"limit:\s*0\b", msg):
                        print(f"    {model}: free daily limit reached - switching model")
                        self.dead.add(model)
                    else:
                        tries += 1
                        wait = retry_delay(msg, 60)
                        print(f"    {model}: rate limit - waiting {wait}s")
                        time.sleep(wait)
                elif code == 400 or "INVALID_ARGUMENT" in msg:
                    print(f"    {model} refused the request ({short(e, 120)}) - switching model")
                    self.dead.add(model)
                else:                                     # server busy / network problem
                    tries += 1
                    self.server_errors[model] = self.server_errors.get(model, 0) + 1
                    if self.server_errors[model] >= 2:
                        self.cooldown[model] = time.time() + 600
                        self.server_errors[model] = 0
                    wait = min(20 * tries, 120)
                    print(f"    Gemini error ({short(e, 120)}) - retrying in {wait}s")
                    time.sleep(wait)
        raise RuntimeError(f"Gemini failed {attempts} times: {last}")


# =========================== TAVILY (SEARCH) ============================

class Search:
    def __init__(self, api_key):
        self.client = TavilyClient(api_key=api_key)

    def run(self, query):
        for attempt in range(1, 4):
            try:
                res = self.client.search(query=query, search_depth=SEARCH_DEPTH,
                                         max_results=RESULTS_PER_SEARCH, include_raw_content=True)
                return (res or {}).get("results", []) or []
            except Exception as e:
                name, msg = type(e).__name__, str(e)
                low = msg.lower()
                if ("InvalidAPIKey" in name or "MissingAPIKey" in name
                        or "unauthorized" in low or "invalid api key" in low):
                    raise ConfigError("Tavily rejected the API key - check the TAVILY_API_KEY secret.")
                if ("UsageLimit" in name or "usage limit" in low or "exceeds your plan" in low
                        or "432" in msg or "433" in msg):
                    raise SearchExhausted("Tavily free search credits are used up for this month")
                wait = 15 * attempt
                print(f"    search error ({short(e, 120)}) - retrying in {wait}s")
                time.sleep(wait)
        raise RuntimeError("search failed 3 times")


# ================================ STATE =================================

def new_state(topic):
    return {"version": STATE_VERSION, "topic": topic, "started": time.time(), "elapsed": 0,
            "steps": 0, "planned": False, "queue": [], "done": [], "failed": [],
            "notes": [], "sources": [], "competitors": {}, "search_credits": 0, "llm_calls": 0}


def load_state(topic):
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, json.JSONDecodeError):
            state = None
        if (state and state.get("version") == STATE_VERSION
                and (not topic or topic == state.get("topic"))):
            state["started"] = time.time() - state.get("elapsed", 0)  # continue the clock
            print(f"Resuming saved research: {state['topic']} ({state['steps']} steps done)")
            return state
        backup = f"state.old.{int(time.time())}.json"
        os.replace(STATE_FILE, backup)
        print(f"Found saved research for a different topic/version - moved it to {backup}")
    if not topic:
        raise ConfigError('No topic given. Usage: python free_research.py "your app / market"')
    return new_state(topic)


def save_state(state):
    state["elapsed"] = time.time() - state["started"]
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)  # atomic: a crash can never leave a half-written file


def elapsed_hours(state):
    return (time.time() - state["started"]) / 3600


def research_deadline(state):
    reserve = min(REPORT_RESERVE_MIN * 60, MAX_HOURS * 3600 * 0.25)
    return state["started"] + MAX_HOURS * 3600 - reserve


def register_source(state, url, title):
    for s in state["sources"]:
        if s["url"] == url:
            return s["id"]
    sid = f"S{len(state['sources']) + 1}"
    state["sources"].append({"id": sid, "url": url, "title": title[:160]})
    return sid


# ============================== QUESTIONS ===============================

def known_keys(state):
    keys = {norm_key(i["question"]) for i in state["queue"]}
    keys |= {norm_key(q) for q in state["done"]}
    keys |= {norm_key(q) for q in state["failed"]}
    if state.get("current"):  # the query being researched right now
        keys.add(norm_key(state["current"]))
    return keys


def add_question(state, question, section=None, front_index=None):
    if not isinstance(question, str):
        return False
    q = " ".join(question.split())[:300]
    if len(q) < 8 or norm_key(q) in known_keys(state):
        return False
    item = {"question": q, "section": to_section(section, q), "tries": 0}
    if front_index is None:
        state["queue"].append(item)
    else:
        state["queue"].insert(front_index, item)
    return True


def add_many(state, items, front=False):
    added = 0
    for question, section in items:
        if add_question(state, question, section, front_index=added if front else None):
            added += 1
    return added


def items_from_reply(data):
    """Accept [{"question","section"}], ["query", ...] or {"questions": [...]}."""
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    items = []
    for d in data if isinstance(data, list) else []:
        if isinstance(d, dict):
            items.append((d.get("question") or d.get("query"), d.get("section")))
        elif isinstance(d, str):
            items.append((d, None))
    return items


def interleave(queue):
    """Mix sections (1,2,3...8,1,2,3...) so every section gets covered early."""
    by_section = {}
    for item in queue:
        by_section.setdefault(item["section"], []).append(item)
    mixed = []
    while any(by_section.values()):
        for s in sorted(by_section):
            if by_section[s]:
                mixed.append(by_section[s].pop(0))
    return mixed


def fallback_questions(topic, year):
    t = topic
    return [
        (f"{t} market size {year}", 1), (f"{t} market growth trends {year}", 1),
        (f"best {t} apps {year}", 2), (f"top {t} app competitors comparison", 2),
        (f"{t} app pricing subscription cost {year}", 3), (f"{t} apps monetization model", 3),
        (f"{t} app reviews complaints reddit", 4), (f"{t} app store reviews what users like", 4),
        (f"{t} app target users demographics", 5), (f"{t} users pain points needs", 5),
        (f"how {t} apps get users marketing strategy", 6), (f"{t} app store optimization keywords", 6),
        (f"{t} app market gaps opportunities", 7), (f"unmet needs {t} app users", 7),
        (f"cost to build {t} app {year}", 8), (f"{t} app regulations privacy risks", 8),
    ]


def coverage(state):
    counts = {n: 0 for n in SECTIONS}
    for note in state["notes"]:
        if note.get("summary"):
            counts[note["section"]] = counts.get(note["section"], 0) + 1
    return counts


def top_competitors(state, limit):
    comps = list(state["competitors"].values())
    comps.sort(key=lambda c: (c.get("mentions", 0),
                              sum(1 for f in COMPETITOR_FIELDS if c.get(f))), reverse=True)
    return comps[:limit]


def merge_competitors(state, competitors, valid_ids):
    if not isinstance(competitors, list):
        return 0
    added = 0
    for c in competitors[:15]:
        if not isinstance(c, dict):
            continue
        name = clean_text(c.get("name"), 60)
        key = norm_key(name)
        if not key or len(key) < 2:
            continue
        entry = state["competitors"].get(key)
        if entry is None:
            entry = state["competitors"][key] = {"name": name, "mentions": 0, "sources": []}
            added += 1
        entry["mentions"] += 1
        for field in COMPETITOR_FIELDS:
            value = clean_text(c.get(field), 200)
            if value and not entry.get(field):
                entry[field] = value
        sid = norm_sid(c.get("source"), valid_ids)
        if sid and sid not in entry["sources"]:
            entry["sources"].append(sid)
    return added


# ============================== AI STEPS ================================

QUESTION_FORMAT = '[{"question": "a search query", "section": 2}]'

RESEARCH_FORMAT = """{
  "summary": "5-10 sentences answering the question with concrete data. Put the source id after each claim, like [S3].",
  "key_facts": [{"fact": "one specific fact: a number, price, rating, download count, app name, date or user quote", "source": "S3"}],
  "competitors": [{"name": "app name", "platforms": "iOS / Android / web", "pricing": "e.g. Free; Premium $4.99/month", "rating": "e.g. 4.7 (App Store)", "downloads": "e.g. 10M+ (Google Play)", "key_features": "short list", "strengths": "", "weaknesses": "", "source": "S3"}],
  "follow_ups": ["0-2 new search queries that would fill an important gap"]
}"""


def plan(state, llm):
    topic, year = state["topic"], datetime.now().year
    print("Planning market research queries...")
    prompt = (
        "You are a senior market research analyst planning research for a mobile app.\n"
        f"App / market: {topic}\nCurrent year: {year}\n\n"
        "Write 20-24 web search queries that together cover EVERY section of this checklist "
        "(at least 2 queries per section):\n" + CHECKLIST + "\n\n"
        "Rules:\n"
        "- Write them like real search-engine queries: specific, 4-12 words, not long sentences.\n"
        "- Include the app category, and the country / target market if one is given.\n"
        f"- Add the year ({year} or {year - 1}) to queries about numbers, prices or rankings.\n"
        "- For reviews, target places like App Store, Google Play and Reddit.\n"
        "- For competitors, use queries that will name specific apps.\n\n"
        "Reply with a JSON array of objects, section = checklist number:\n" + QUESTION_FORMAT
    )
    items = []
    try:
        items = items_from_reply(llm.ask(prompt, want_json=True, tier="smart"))
    except (QuotaExhausted, ConfigError):
        raise
    except Exception as e:
        print(f"  AI planning failed ({short(e)}) - using built-in queries")
    added = add_many(state, items)
    if added < 10:
        added += add_many(state, fallback_questions(topic, year))
    state["queue"] = interleave(state["queue"])
    state["planned"] = True
    print(f"  {len(state['queue'])} queries planned")


def research(state, item, llm, search):
    question, section = item["question"], item["section"]
    results = search.run(question)
    state["search_credits"] += CREDITS_PER_SEARCH

    blocks, ids = [], set()
    for r in results:
        url = (r.get("url") or "").strip()
        if not url:
            continue
        title = " ".join(str(r.get("title") or url).split())
        text = (r.get("content") or "").strip()
        extra = excerpt(r.get("raw_content"), question)
        if extra and extra[:150] not in text:
            text = f"{text}\n{extra}" if text else extra
        if len(text) < 40:
            continue
        sid = register_source(state, url, title)
        ids.add(sid)
        blocks.append(f"[{sid}] {title}\nURL: {url}\n{text[:3500]}")

    if not blocks:
        state["notes"].append({"question": question, "section": section, "summary": "",
                               "facts": [], "sources": []})
        print("    no usable search results")
        return

    title, desc = SECTIONS[section]
    prompt = (
        f"You are a market research analyst researching this app / market: {state['topic']}\n"
        f"Checklist section: {title} ({desc})\n"
        f"Research question: {question}\n\n"
        "SEARCH RESULTS:\n\n" + "\n\n---\n\n".join(blocks) + "\n\n"
        "Rules:\n"
        "- Use ONLY information in these search results. Never invent numbers, prices, ratings or app names.\n"
        "- Put the source id (like [S3]) after every claim in the summary.\n"
        "- Keep the year / date of any number when the source gives one.\n"
        "- If the results don't answer the question, say so briefly and leave the lists empty.\n"
        "- 'competitors' = only real apps in this market that the results mention; use \"\" for unknown fields.\n\n"
        "Reply with JSON in exactly this format:\n" + RESEARCH_FORMAT
    )
    data = llm.ask(prompt, want_json=True, tier="fast")
    if not isinstance(data, dict):
        raise ValueError("unexpected reply format")

    summary = clean_text(data.get("summary"), 2500)
    facts = []
    for f in (data.get("key_facts") or [])[:10]:
        if isinstance(f, dict):
            fact = clean_text(f.get("fact"), 300)
            if fact:
                facts.append({"fact": fact, "source": norm_sid(f.get("source"), ids)})
        elif isinstance(f, str) and clean_text(f, 300):
            facts.append({"fact": clean_text(f, 300), "source": ""})
    new_comps = merge_competitors(state, data.get("competitors"), ids)
    state["notes"].append({"question": question, "section": section, "summary": summary,
                           "facts": facts, "sources": sorted(ids, key=sid_num)})

    followed = 0
    for fq in (data.get("follow_ups") or [])[:2]:
        if len(state["queue"]) < (MAX_STEPS - state["steps"]) + 5:
            followed += add_question(state, fq, guess_section(fq, section))
    print(f"    -> {len(facts)} facts, {len(ids)} sources, {new_comps} new competitors, "
          f"{followed} follow-up queries")


def review(state, llm):
    print("  Reviewing coverage and gaps...")
    counts = coverage(state)
    cov_text = "\n".join(f"{n}. {SECTIONS[n][0]}: {counts[n]} notes with data" for n in SECTIONS)
    digest = "\n".join(f"- [{n['section']}] {n['question']}: {n['summary'][:220]}"
                       for n in state["notes"][-60:] if n.get("summary")) or "(none yet)"
    queued = "\n".join(f"- [{i['section']}] {i['question']}" for i in state["queue"][:40]) or "(empty)"
    comps = ", ".join(
        f"{c['name']}{' (no price yet)' if not c.get('pricing') else ''}"
        for c in top_competitors(state, 20)) or "(none yet)"
    prompt = (
        f"You are reviewing market research for this app / market: {state['topic']}\n\n"
        f"CHECKLIST:\n{CHECKLIST}\n\nNOTES PER SECTION:\n{cov_text}\n\n"
        f"COMPETITORS FOUND: {comps}\n\nRECENT FINDINGS:\n{digest}\n\nALREADY QUEUED:\n{queued}\n\n"
        "Find the weakest sections and the most important missing data (for example: no market "
        "size number, competitors without prices, no review complaints, no marketing channels). "
        "Also dig into the most important competitors by name (pricing, reviews, features).\n"
        "Write up to 6 NEW search queries (4-12 words each) that are not already done or queued.\n"
        "Reply with a JSON array (empty array if nothing important is missing):\n" + QUESTION_FORMAT
    )
    added = add_many(state, items_from_reply(llm.ask(prompt, want_json=True, tier="smart"))[:6],
                     front=True)
    print(f"    added {added} gap-filling queries")


# ============================ RESEARCH LOOP =============================

def pause_seconds(state, deadline, durations):
    """Spread the remaining steps evenly over the remaining time."""
    steps_left = MAX_STEPS - state["steps"]
    time_left = deadline - time.time()
    if steps_left <= 0 or time_left <= 0:
        return 0
    recent = durations[-10:]
    avg = sum(recent) / len(recent) if recent else 30
    wait = min(max(MIN_PAUSE, time_left / steps_left - avg), MAX_PAUSE)
    return int(max(0, min(wait, time_left)))


def research_loop(state, llm, search):
    deadline = research_deadline(state)
    durations = []
    while True:
        if state["steps"] >= MAX_STEPS:
            reason = f"reached the step limit ({MAX_STEPS})"
            break
        if time.time() >= deadline:
            reason = "reached the time limit"
            break
        try:
            if not state["queue"]:
                try:
                    review(state, llm)
                except (QuotaExhausted, ConfigError):
                    raise
                except Exception as e:
                    print(f"    gap review failed ({short(e)})")
                save_state(state)
                if not state["queue"]:
                    reason = "no more useful queries to research"
                    break

            item = state["queue"].pop(0)
            state["steps"] += 1
            started = time.time()
            print(f"[step {state['steps']}/{MAX_STEPS} | {elapsed_hours(state):.2f}h | "
                  f"{len(state['queue'])} queued | {SECTIONS[item['section']][0]}] {item['question']}")
            state["current"] = item["question"]
            try:
                research(state, item, llm, search)
                state["done"].append(item["question"])
            except (QuotaExhausted, SearchExhausted, ConfigError):
                state["queue"].insert(0, item)
                state["steps"] -= 1
                raise
            except Exception as e:
                item["tries"] = item.get("tries", 0) + 1
                print(f"    step failed: {short(e)}")
                if item["tries"] < 2:
                    state["queue"].append(item)
                else:
                    state["failed"].append(item["question"])
            finally:
                state["current"] = ""

            if state["steps"] % REVIEW_EVERY == 0 and time.time() < deadline:
                try:
                    review(state, llm)
                except (QuotaExhausted, ConfigError):
                    raise
                except Exception as e:
                    print(f"    gap review skipped ({short(e)})")
        except QuotaExhausted as e:
            reason = f"Gemini free quota used up ({e})"
            break
        except SearchExhausted as e:
            reason = str(e)
            break

        save_state(state)
        write_notes(state)
        durations.append(time.time() - started)
        wait = pause_seconds(state, deadline, durations)
        if wait > 0 and state["queue"] and state["steps"] < MAX_STEPS:
            print(f"    next step in {wait}s")
            time.sleep(wait)

    save_state(state)
    write_notes(state)
    print(f"\nResearch finished: {reason}.")
    return reason


# =============================== REPORT =================================

REPORT_STRUCTURE = """# Market Research: <app / market>
_One line: research date and scope._

## 1. Executive summary
5-8 bullets: how attractive this market is for a new app and why, the biggest opportunity, the biggest risk.

## 2. Market size and trends
## 3. Competitor analysis
A markdown table: | App | Key features | Pricing | Rating | Downloads | Strengths | Weaknesses |
Then 1-2 sentences on each of the top 3-5 competitors.
## 4. Pricing and monetisation
Typical price points, which models work in this category, a suggested starting price range.
## 5. Target users and their pain points
## 6. What users complain about (from reviews)
## 7. How competitors get users
## 8. SWOT for a new app entering this market
Four bullet lists: Strengths, Weaknesses, Opportunities, Threats.
## 9. Gaps and opportunities
## 10. Recommendations
Concrete: must-have features for version 1, the main differentiator, starting price, first 3 marketing steps.
## 11. Risks and unknowns
Include what this research could NOT find and what to verify manually."""


def notes_text(state, with_facts=True):
    parts = []
    for n, (title, _) in SECTIONS.items():
        notes = [x for x in state["notes"] if x["section"] == n and x.get("summary")]
        if not notes:
            continue
        parts.append(f"## Section {n}: {title}")
        for x in notes:
            parts.append(f"Q: {x['question']}\nSummary: {x['summary']}")
            if with_facts and x.get("facts"):
                parts.append("Facts:\n" + "\n".join(
                    f"- {f['fact']}" + (f" [{f['source']}]" if f.get("source") else "")
                    for f in x["facts"]))
    return "\n\n".join(parts)


def build_report_prompt(state):
    notes = notes_text(state)
    if len(notes) > 350_000:
        notes = notes_text(state, with_facts=False)[:350_000]
    comps = [{k: v for k, v in c.items() if k != "mentions"} for c in top_competitors(state, 15)]
    with_data = sum(1 for x in state["notes"] if x.get("summary"))
    return (
        f"Write a professional app market research report for: {state['topic']}\n"
        f"Research date: {now_utc()[:10]}. Based on {with_data} research notes from "
        f"{len(state['sources'])} web sources.\n\n"
        "RULES:\n"
        "- Use ONLY the research notes and competitor data below. Do not invent numbers, prices, "
        "ratings, app names or URLs.\n"
        "- Cite sources with their ids in square brackets right after each claim, e.g. [S4] or "
        "[S4] [S9]. Only use ids that appear in the notes.\n"
        "- If sources disagree, give the range and cite both.\n"
        "- If a section has no data, write 'Not enough data found' and say what to check manually.\n"
        "- Your own analysis and recommendations need no citation, but every fact does.\n"
        "- Be specific and practical. Aim for roughly 2,000-3,500 words.\n"
        "- Do NOT write a Sources or References section - it is added automatically.\n\n"
        "USE EXACTLY THIS STRUCTURE:\n" + REPORT_STRUCTURE + "\n\n"
        "COMPETITOR DATA (merged from all searches):\n"
        + json.dumps(comps, ensure_ascii=False, indent=1) + "\n\n"
        "RESEARCH NOTES (grouped by checklist section):\n" + notes
    )


def tidy_ai_report(body):
    body = body.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", body).strip()
    # drop any Sources/References section the AI wrote anyway (ours is built from real data)
    body = re.sub(r"\n#{1,6}\s*(?:\d+\.\s*)?(?:Sources|References)\s*\n[\s\S]*\Z", "", body)
    # "[S1, S2]" -> "[S1] [S2]"  and  "[S1][S2]" -> "[S1] [S2]"  so each one becomes a link
    body = re.sub(r"\[(S\d+(?:\s*[,;]\s*S\d+)+)\]",
                  lambda m: " ".join(f"[{x.strip()}]" for x in re.split(r"[,;]", m.group(1))), body)
    body = re.sub(r"\](?=\[S\d+\])", "] ", body)
    return body.strip()


def fallback_body(state, why):
    lines = [f"# Market Research: {state['topic']}",
             f"_Summary of the collected research notes ({why})._", ""]
    any_data = False
    for n, (title, _) in SECTIONS.items():
        notes = [x for x in state["notes"] if x["section"] == n and x.get("summary")]
        if not notes:
            continue
        any_data = True
        lines.append(f"## {n}. {title}")
        for x in notes:
            lines += [f"**{x['question']}**", "", x["summary"], ""]
            for f in x.get("facts", []):
                lines.append(f"- {f['fact']}" + (f" [{f['source']}]" if f.get("source") else ""))
            lines.append("")
    if not any_data:
        lines.append("No useful data was collected. Check the run log for errors.")
    return "\n".join(lines).strip()


def competitor_appendix(state):
    comps = top_competitors(state, 25)
    if not comps:
        return ""
    rows = ["## Appendix: competitor data collected", "",
            "| App | Platforms | Pricing | Rating | Downloads | Key features | Sources |",
            "|---|---|---|---|---|---|---|"]
    for c in comps:
        srcs = " ".join(f"[{s}]" for s in sorted(c.get("sources", []), key=sid_num)[:4]) or "-"
        rows.append(f"| {md_cell(c['name'], 60)} | {md_cell(c.get('platforms'), 40)} | "
                    f"{md_cell(c.get('pricing'))} | {md_cell(c.get('rating'), 50)} | "
                    f"{md_cell(c.get('downloads'), 50)} | {md_cell(c.get('key_features'), 160)} | {srcs} |")
    return "\n".join(rows)


def sources_section(state, text=None):
    by_id = {s["id"]: s for s in state["sources"]}
    cited = {f"S{int(n)}" for n in re.findall(r"\[S(\d+)\]", text or "")} & set(by_id)
    if not cited:  # nothing cited -> list every source behind a note
        cited = {sid for x in state["notes"] for sid in x.get("sources", [])} & set(by_id)
    if not cited:
        return ""
    ids = sorted(cited, key=sid_num)
    lines = ["## Sources", ""]
    for sid in ids:
        s = by_id[sid]
        title = s["title"].replace("[", "(").replace("]", ")")
        lines.append(f"- **[{sid}]** {title} - <{s['url']}>")
    # link definitions: make every [S#] in the text a clickable link
    lines.append("")
    lines += [f"[{sid}]: {by_id[sid]['url']}" for sid in ids]
    return "\n".join(lines)


def about_section(state, llm, reason, ai_written):
    with_data = sum(1 for x in state["notes"] if x.get("summary"))
    models = ", ".join(f"{m} ({n})" for m, n in sorted((llm.used if llm else {}).items(),
                                                       key=lambda kv: -kv[1])) or "-"
    return "\n".join([
        "## About this research", "",
        f"- Finished: {now_utc()}",
        f"- Run time: {elapsed_hours(state):.2f} hours ({reason})",
        f"- Research steps: {state['steps']} ({with_data} with useful data, "
        f"{len(state['failed'])} failed)",
        f"- Web sources: {len(state['sources'])} | Tavily credits used: {state['search_credits']}",
        f"- AI requests: {state.get('llm_calls', 0)} | Models used: {models}",
        f"- Report written by: {'AI from the research notes' if ai_written else 'automatic summary of the notes'}",
        "- Facts come from web search results. Check the key numbers in the sources before "
        "making big decisions.",
    ])


def notes_markdown(state):
    body = fallback_body(state, f"progress notes, updated {now_utc()}")
    parts = [body, competitor_appendix(state), sources_section(state, body)]
    return "\n\n".join(p for p in parts if p) + "\n"


def write_notes(state):
    with open(NOTES_FILE, "w", encoding="utf-8") as f:
        f.write(notes_markdown(state))


def finish(state, llm, reason, use_ai=True):
    body, ai_written = None, False
    has_data = any(x.get("summary") for x in state["notes"])
    if use_ai and llm and has_data:
        print("Writing the final report...")
        try:
            body = tidy_ai_report(llm.ask(build_report_prompt(state), tier="smart", attempts=4))
            ai_written = len(body) > 500
        except Exception as e:
            print(f"  AI report failed ({short(e)}) - writing the report from the notes instead")
    if not ai_written:
        body = fallback_body(state, "the AI write-up was not available" if has_data else reason)
    parts = [body, competitor_appendix(state), sources_section(state, body),
             about_section(state, llm, reason, ai_written)]
    report = "\n\n".join(p for p in parts if p) + "\n"
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    save_state(state)  # include the report's AI request in the saved totals
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:  # show the report on the GitHub run page
        try:
            with open(summary_file, "a", encoding="utf-8") as f:
                f.write(report[:900_000])
        except OSError:
            pass
    print(f"Report saved to {REPORT_FILE} ({len(report.split())} words, "
          f"{len(state['sources'])} sources, {state['search_credits']} search credits, "
          f"{state.get('llm_calls', 0)} AI requests).")


# ================================= MAIN =================================

def _stop(signum, frame):
    raise KeyboardInterrupt


def main():
    topic = (" ".join(sys.argv[1:]).strip() or (os.getenv("TOPIC") or "").strip())[:500]
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    missing = [n for n, v in (("GEMINI_API_KEY", gemini_key), ("TAVILY_API_KEY", tavily_key)) if not v]
    if missing:
        print(f"ERROR: missing {', '.join(missing)}. On GitHub add them under Settings -> "
              "Secrets and variables -> Actions. Locally: export NAME=\"your-key\".")
        sys.exit(1)
    if ON_GITHUB and REQUESTED_HOURS > GITHUB_MAX_HOURS:
        print(f"NOTE: GitHub stops jobs at 6 hours, so MAX_HOURS is capped at {GITHUB_MAX_HOURS}.")
    signal.signal(signal.SIGTERM, _stop)

    state, llm = None, None
    try:
        state = load_state(topic)
        llm = Gemini(gemini_key)
        llm.counter = state
        search = Search(tavily_key)
        print(f"Topic: {state['topic']}")
        print(f"Plan: up to {MAX_STEPS} steps over {MAX_HOURS:g} h | search depth: {SEARCH_DEPTH} | "
              f"Gemini models: {', '.join(llm.ranked[:5])}")
        if not state.get("planned"):
            plan(state, llm)
            save_state(state)
            write_notes(state)
        reason = research_loop(state, llm, search)
        finish(state, llm, reason)
    except KeyboardInterrupt:
        print("\nStopped early - saving progress and writing a report from what was collected...")
        if state:
            save_state(state)
            finish(state, llm, "stopped early", use_ai=False)
        sys.exit(130)
    except ConfigError as e:
        print(f"\nERROR: {e}")
        if state and state["notes"]:
            save_state(state)
            finish(state, llm, "stopped by an error", use_ai=False)
        sys.exit(1)
    except QuotaExhausted as e:
        print(f"\nERROR: {e}. The free Gemini quota resets daily - try again tomorrow, "
              "or set a different model in the gemini_model box.")
        if state:
            save_state(state)
            finish(state, llm, "Gemini quota used up", use_ai=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
