"""Simple deterministic rubric grader for the curated concurrency tasks."""

from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def grade_answer(task: dict, answer: str) -> dict:
    """A task passes when each required alternative group has a text match."""
    normalized = normalize(answer)
    exact_answer = task.get("exact_answer")
    if exact_answer is not None:
        cleaned = re.sub(r"<\|[^>]+\|>", "", normalized).strip(" \t\n\r.,!?:;\"'`*_-")
        expected = normalize(exact_answer).strip(" \t\n\r.,!?:;\"'`*_-" )
        return {
            "task_id": task["id"],
            "passed": cleaned == expected,
            "exact_match": cleaned == expected,
            "expected": expected,
        }
    groups = task.get("required_groups", [])
    matched = [
        any(normalize(term) in normalized for term in alternatives)
        for alternatives in groups
    ]
    forbidden = [
        phrase for phrase in task.get("forbidden_phrases", [])
        if normalize(phrase) in normalized
    ]
    passed = all(matched) and not forbidden
    return {
        "task_id": task["id"],
        "passed": passed,
        "matched_required_groups": matched,
        "forbidden_matches": forbidden,
    }


def score_set(tasks: list[dict], answers: dict[str, str]) -> dict:
    results = [grade_answer(task, answers.get(task["id"], "")) for task in tasks]
    passed = sum(item["passed"] for item in results)
    return {
        "score": passed / len(tasks) if tasks else None,
        "passed": passed,
        "total": len(tasks),
        "results": results,
    }
