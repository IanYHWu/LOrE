"""Read LOrE harness rollouts and render the pieces the idea-annotation prompts need.

Input is the rollout JSONL written by ``inference/lore/run.py``: one trajectory per line, with
``problem_id``, ``sample_idx``, ``problem`` and ``steps``. Each step has a ``role`` (``mr``
orchestrator, ``e`` executor, ``fa`` final answer), a 1-based ``layer_idx`` (the round), a
``direction_idx`` within the round, the executor's assigned ``direction`` and the model's ``raw``
output.

Executor reports are cited in later directions as "Exploration <L><s>", where ``L`` is the
0-based layer and ``s`` the direction slot (``a``, ``b``, ...): "Exploration 2b" is the second
direction of round 3.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SUMMARY_RE = re.compile(r"<summary>(.*?)(</summary>|$)", re.S)
_EXPLORATION_RE = re.compile(r"(?<![\w^{_.])(\d{1,2})([a-h])(?![\w])")


@dataclass(frozen=True)
class Run:
    key: str  # "<problem_id>|<sample_idx>"
    problem_id: str
    sample_idx: int
    problem: str
    reference: str
    steps: list[dict[str, Any]]

    def executions(self, round_idx: int) -> list[dict[str, Any]]:
        """Executor steps of one round, in direction order."""
        return sorted(
            (s for s in self.steps if s.get("role") == "e" and s.get("layer_idx") == round_idx),
            key=lambda s: s["direction_idx"],
        )

    @property
    def n_rounds(self) -> int:
        """Last round that has at least one executor step."""
        rounds = [s["layer_idx"] for s in self.steps if s.get("role") == "e"]
        return max(rounds) if rounds else 0


def load_runs(rollouts: Path, problems: Path, answer_field: str = "gold_answer") -> dict[str, Run]:
    """Load every rollout, attaching the reference answer from the problems JSONL."""
    refs: dict[str, str] = {}
    for line in problems.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answer = row.get(answer_field, row.get("answer"))
        if answer is None:
            continue
        refs[row["problem_id"]] = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    runs: dict[str, Run] = {}
    for line in rollouts.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid, si = row["problem_id"], int(row.get("sample_idx", 0))
        if pid not in refs:
            raise ValueError(f"no reference answer for {pid} in {problems}")
        key = f"{pid}|{si}"
        runs[key] = Run(key, pid, si, row["problem"].strip(), refs[pid], row["steps"])
    return runs


# ----- text helpers ---------------------------------------------------------------------------
def report_of(raw: str | None) -> str:
    """An executor's report: its last ``<summary>`` block, else everything after ``</think>``."""
    m = _SUMMARY_RE.search(raw or "")
    return (m.group(1) if m else (raw or "").rsplit("</think>", 1)[-1]).strip()


def thinking_of(raw: str | None) -> str:
    raw = raw or ""
    return raw.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in raw else ""


def clip(text: str, n: int) -> str:
    """Keep the first third and last two thirds of an ``n``-character budget."""
    return text if len(text) <= n else text[: n // 3] + "\n[... omitted ...]\n" + text[-2 * n // 3 :]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def is_verbatim(quote: str, text: str) -> bool:
    """Quote check that tolerates punctuation and LaTeX escaping: at least 75% of the quote's
    10-character shingles (after dropping everything but lowercase letters and digits) must
    occur in the text."""
    q, t = _norm(quote), _norm(text)
    if len(q) < 10:
        return bool(q) and q in t
    shingles = [q[i : i + 10] for i in range(len(q) - 9)]
    return sum(s in t for s in shingles) >= 0.75 * len(shingles)


# ----- prompt pieces --------------------------------------------------------------------------
def cited_reports(run: Run, round_idx: int) -> dict[tuple[int, str], str]:
    """Reports a round's directions can refer to: any earlier report they cite by label, plus
    every report of the previous round. Keyed by (0-based layer, slot letter)."""
    out: dict[tuple[int, str], str] = {}
    text = " ".join(s["direction"] or "" for s in run.executions(round_idx))
    for layer, slot in _EXPLORATION_RE.findall(text):
        for s in run.executions(int(layer) + 1):
            if s["direction_idx"] == ord(slot) - 97 and int(layer) + 1 < round_idx:
                out[(int(layer), slot)] = clip(report_of(s["raw"]), 7000)
    for s in run.executions(round_idx - 1) if round_idx > 1 else []:
        out.setdefault((round_idx - 2, chr(97 + s["direction_idx"])), clip(report_of(s["raw"]), 5000))
    return out


def cited_cards(run: Run, position: tuple[int, int], card_ids: dict[str, tuple[int, int]]) -> str:
    """Ids of the cards whose executions the direction at ``position`` (round, 1-based number)
    cites by label, or "none"."""
    by_position = {v: c for c, v in card_ids.items()}
    text = run.executions(position[0])[position[1] - 1]["direction"] or ""
    out = []
    for layer, slot in _EXPLORATION_RE.findall(text):
        for j, s in enumerate(run.executions(int(layer) + 1), 1):
            if (
                s["direction_idx"] == ord(slot) - 97
                and int(layer) + 1 < position[0]
                and (int(layer) + 1, j) in by_position
            ):
                out.append(by_position[(int(layer) + 1, j)])
    return ", ".join(sorted(set(out))) or "none"


def rounds_text(run: Run, rounds: range, thinking_chars: int = 12000, report_chars: int = 4500) -> str:
    """Everything the system did in ``rounds``: orchestrator thinking, then each direction and its
    report. Rounds are renumbered from 1."""
    out = []
    for i, layer in enumerate(rounds, 1):
        mr = [s for s in run.steps if s.get("role") == "mr" and s.get("layer_idx") == layer]
        parts = [f"######## ROUND {i} ########"]
        parts += [f"[Orchestrator thinking, clipped]\n{clip(thinking_of(s['raw']), thinking_chars)}" for s in mr]
        parts += [
            f"--- Direction {j} ---\n{s['direction']}\n[Report]\n{clip(report_of(s['raw']), report_chars)}"
            for j, s in enumerate(run.executions(layer), 1)
        ]
        out.append("\n\n".join(parts))
    return "\n\n".join(out)
