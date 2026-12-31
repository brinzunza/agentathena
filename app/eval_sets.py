"""
Evaluation sets: the questions a chat's agent is measured on, and what counts as a good answer.

A set belongs to a chat, because the documents it asks about do. Each case is a question plus checks that are decided
by rules, not by opinion, so the same answer always scores the same:

    contains / contains_any / not_contains   words or phrases the answer must (or must not) include
    regex                                    a pattern the answer must match
    cites                                    documents the answer must have been drawn from
    tools_used / tools_avoided               tools the agent must (or must not) have called
    max_steps                                the most tool calls it may take

and, only when a rule can't say it, a `rubric` that a model grades from 0 to 1 (the evaluator is a model, so its
verdicts are noisier than the rules; the runtime keeps them apart). A case with no checks only has to be answered.

Grading never raises: a broken pattern or a failed judge call fails that check with the reason.
"""

import json
import os
import re
import uuid
from typing import Callable, Dict, List, Optional, Tuple

import chat_manager

MAX_CASES = 200
MAX_QUESTION = 2000
MAX_LIST = 20
MAX_TEXT = 300
LIST_CHECKS = ("contains", "contains_any", "not_contains", "cites", "tools_used", "tools_avoided")


def _path(chat_id: str) -> str:
    return os.path.join(chat_manager._chat_dir(chat_id), "evals.json")


def _strings(value, limit: int = MAX_LIST) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    found = []
    for item in value:
        text = str(item).strip()[:MAX_TEXT] if item is not None else ""
        if text and text.lower() not in [f.lower() for f in found]:       # checks ignore case, so "A" and "a" are one
            found.append(text)
    return found[:limit]


def clean_case(raw: dict, known_ids: Optional[set] = None) -> dict:
    """A usable case from whatever was sent. Raises ValueError saying what is wrong."""
    if not isinstance(raw, dict):
        raise ValueError("a case is an object with a question")
    question = str(raw.get("question") or "").strip()
    if not question:
        raise ValueError("every case needs a question")
    if len(question) > MAX_QUESTION:
        raise ValueError(f"a question can be at most {MAX_QUESTION} characters")
    checks_in = raw.get("checks") if isinstance(raw.get("checks"), dict) else {}
    checks: Dict[str, object] = {}
    for key in LIST_CHECKS:
        found = _strings(checks_in.get(key))
        if found:
            checks[key] = found
    pattern = str(checks_in.get("regex") or "").strip()[:MAX_TEXT]
    if pattern:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"the pattern {pattern!r} isn't valid: {error}")
        checks["regex"] = pattern
    max_steps = checks_in.get("max_steps")
    if isinstance(max_steps, (int, float)) and not isinstance(max_steps, bool) and 0 <= max_steps <= 50:
        checks["max_steps"] = int(max_steps)
    case_id = str(raw.get("id") or "").strip()[:40]
    if not case_id or (known_ids is not None and case_id in known_ids):
        case_id = uuid.uuid4().hex[:8]
    return {"id": case_id, "question": question, "checks": checks,
            "rubric": str(raw.get("rubric") or "").strip()[:MAX_TEXT * 3], "note": str(raw.get("note") or "").strip()[:MAX_TEXT]}


def clean_cases(raw_cases) -> List[dict]:
    if not isinstance(raw_cases, list):
        raise ValueError("cases must be a list")
    if len(raw_cases) > MAX_CASES:
        raise ValueError(f"an evaluation set can hold at most {MAX_CASES} cases")
    cases, seen = [], set()
    for number, raw in enumerate(raw_cases, 1):
        try:
            case = clean_case(raw, seen)
        except ValueError as error:
            raise ValueError(f"case {number}: {error}")
        seen.add(case["id"])
        cases.append(case)
    return cases


def load(chat_id: str) -> List[dict]:
    """The chat's cases; none if it has no set or the file can't be read."""
    if not chat_manager.chat_exists(chat_id):
        raise ValueError(f"Chat not found: {chat_id}")
    try:
        with open(_path(chat_id), "r", encoding="utf-8") as f:
            data = json.load(f)
        return clean_cases(data.get("cases", []))
    except (OSError, ValueError, AttributeError):
        return []


def save(chat_id: str, raw_cases) -> List[dict]:
    """Replace the chat's set. Raises ValueError for a case that can't be used."""
    if not chat_manager.chat_exists(chat_id):
        raise ValueError(f"Chat not found: {chat_id}")
    cases = clean_cases(raw_cases)
    chat_manager._write_json_atomic(_path(chat_id), {"version": 1, "cases": cases})
    return cases


def from_questions(questions: List[str]) -> List[dict]:
    """Cases from plain questions (each only has to be answered), for starting a set from a chat's own history."""
    return clean_cases([{"question": q} for q in questions if str(q).strip()])


# --- grading ---

def _check(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def rule_checks(case: dict, run: dict) -> List[dict]:
    """Every rule of a case against one run: {answer, sources (document names), tools (names called), steps, error}."""
    answer = run.get("answer") or ""
    lowered = answer.lower()
    checks_in = case.get("checks") or {}
    results = [_check("answered", bool(answer.strip()) and not run.get("error"), run.get("error") or "")]
    for phrase in checks_in.get("contains", []):
        results.append(_check(f"contains “{phrase}”", phrase.lower() in lowered))
    any_of = checks_in.get("contains_any", [])
    if any_of:
        results.append(_check("contains one of " + ", ".join(f"“{p}”" for p in any_of), any(p.lower() in lowered for p in any_of)))
    for phrase in checks_in.get("not_contains", []):
        results.append(_check(f"doesn't contain “{phrase}”", phrase.lower() not in lowered))
    if checks_in.get("regex"):
        try:
            results.append(_check("matches the pattern", re.search(checks_in["regex"], answer, re.IGNORECASE | re.DOTALL) is not None))
        except re.error as error:
            results.append(_check("matches the pattern", False, str(error)))
    sources = {s.lower() for s in run.get("sources") or []}
    for name in checks_in.get("cites", []):
        results.append(_check(f"cites {name}", name.lower() in sources or any(name.lower() in s for s in sources)))
    tools = run.get("tools") or []
    for name in checks_in.get("tools_used", []):
        results.append(_check(f"calls {name}", name in tools))
    for name in checks_in.get("tools_avoided", []):
        results.append(_check(f"doesn't call {name}", name not in tools))
    if "max_steps" in checks_in:
        steps = run.get("steps") or 0
        results.append(_check(f"at most {checks_in['max_steps']} steps", steps <= checks_in["max_steps"], f"{steps} used"))
    return results


JUDGE_PROMPT = """You are grading an answer to a question. Grade only against the rubric, not your own view of the topic.

Question:
{question}

Answer:
{answer}

Rubric:
{rubric}

Reply with JSON only: {{"score": a number from 0 (fails the rubric) to 1 (fully meets it), "reason": "one short sentence"}}"""


def parse_judgement(text: str) -> Tuple[float, str]:
    """(score 0..1, reason) from a judge's reply. Raises ValueError if there is no usable score."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("the judge didn't reply with JSON")
    data = json.loads(match.group(0))
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("the judge gave no score")
    return max(0.0, min(1.0, float(score))), str(data.get("reason") or "")[:MAX_TEXT]


def judge_with(llm) -> Callable[[str, str, str], Tuple[float, str]]:
    """A judge function backed by a chat model (anything with .invoke)."""
    def judge(question: str, answer: str, rubric: str) -> Tuple[float, str]:
        from langchain_core.messages import HumanMessage
        reply = llm.invoke([HumanMessage(content=JUDGE_PROMPT.format(question=question, answer=answer[:6000], rubric=rubric))])
        return parse_judgement(getattr(reply, "content", reply) if not isinstance(reply, str) else reply)
    return judge


JUDGE_PASS = 0.7        # a rubric score at or above this counts as a pass


def grade(case: dict, run: dict, judge: Optional[Callable] = None) -> dict:
    """
    {passed, score, checks, judged}: score is the share of checks that held (a rubric counts as its 0..1 score),
    passed means every check held. Without a judge a rubric is skipped, and `judged` says so.
    """
    checks = rule_checks(case, run)
    judged = None
    rubric = case.get("rubric")
    if rubric and not run.get("error"):
        if judge is None:
            judged = "skipped: no judge"
        else:
            try:
                score, reason = judge(case["question"], run.get("answer") or "", rubric)
                checks.append({"name": "meets the rubric", "ok": score >= JUDGE_PASS, "detail": f"{score:.2f}: {reason}", "score": score})
                judged = "judged"
            except Exception as error:
                checks.append(_check("meets the rubric", False, f"the judge failed: {error}"))
                judged = "judge failed"
    total = sum(c.get("score", 1.0 if c["ok"] else 0.0) for c in checks)
    return {"passed": all(c["ok"] for c in checks), "score": round(total / len(checks), 4), "checks": checks, "judged": judged}
