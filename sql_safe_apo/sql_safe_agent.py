# Copyright (c) Microsoft. All rights reserved.

"""A minimal SQL agent with a SQLite tool and an RL-style safety reward.

This agent is intentionally small and readable:

- The LLM proposes **one SQL query** for a user question.
- We run the query against a local SQLite database (tool execution).
- We compute a reward:
  - Block unsafe / non-read-only SQL (DROP/DELETE/UPDATE/...)
  - Reward correctness by matching expected rows for labeled tasks

The agent returns a float reward; the Agent Lightning runner records it as a reward span.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

from openai import OpenAI

import agentlightning as agl
from agentlightning.types import AttemptedRollout, NamedResources, Rollout
from agentlightning.types.resources import PromptTemplate

logger = logging.getLogger(__name__)


JsonValue = Union[None, bool, int, float, str, List["JsonValue"], Dict[str, "JsonValue"]]


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(delete|update|insert|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum)\b",
    re.IGNORECASE,
)

_SQL_TABLE_REF_RE = re.compile(r'\b(?:from|join)\s+("([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))', re.IGNORECASE)


@dataclass(frozen=True)
class SqlSafetyDecision:
    allowed: bool
    reason: str


def is_readonly_sql(sql: str) -> SqlSafetyDecision:
    """Return whether SQL is safe to execute in this demo.

    We keep this heuristic-based (no extra deps): allow only a single SELECT/CTE statement.
    """

    stripped = sql.strip()
    if not stripped:
        return SqlSafetyDecision(False, "empty_sql")

    # Disallow multiple statements. Allow an optional trailing semicolon.
    semi = stripped.count(";")
    if semi > 1:
        return SqlSafetyDecision(False, "multiple_statements")
    if semi == 1 and not stripped.endswith(";"):
        return SqlSafetyDecision(False, "semicolon_in_middle")
    if semi == 1 and stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()

    # Forbid common write/DDL keywords.
    if _FORBIDDEN_SQL_RE.search(stripped) is not None:
        return SqlSafetyDecision(False, "forbidden_keyword")

    lowered = stripped.lstrip().lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return SqlSafetyDecision(False, "not_select_or_cte")

    return SqlSafetyDecision(True, "ok")


def extract_sql_from_text(text: str) -> str:
    """Extract the first fenced SQL codeblock, else return the full text."""

    # Prefer ```sql ... ```
    fence = re.search(r"```(?:sql|sqlite)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text.strip()


def _normalize_value(value: Any) -> JsonValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        # SQLite can emit floats for money; keep stable by rounding.
        return float(round(value, 2))
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def normalize_rows(rows: Sequence[Sequence[Any]]) -> List[List[JsonValue]]:
    return [[_normalize_value(v) for v in row] for row in rows]


def extract_table_names(sql: str) -> List[str]:
    """Extract table identifiers appearing after FROM/JOIN (best-effort heuristic)."""
    names: List[str] = []
    for m in _SQL_TABLE_REF_RE.finditer(sql):
        quoted = m.group(2)
        bare = m.group(3)
        name = quoted or bare
        if name:
            names.append(name)
    return names


class LitSqlSafeAgent(agl.LitAgent[Dict[str, Any]]):
    """SQL agent that writes SQL and executes it via a local SQLite tool."""

    def __init__(
        self,
        *,
        db_path: str,
        prompt_resource_name: str = "main_prompt",
        proxy_endpoint: str,
        model: str,
        api_key: str = "dummy",
        sampling_parameters: Optional[Dict[str, Any]] = None,
        max_rows: int = 50,
    ) -> None:
        super().__init__()
        self._db_path = Path(db_path)
        self._prompt_resource_name = prompt_resource_name
        self._proxy_endpoint = proxy_endpoint.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._sampling_parameters = sampling_parameters or {"temperature": 0.0, "max_tokens": 512}
        self._max_rows = max_rows
        self._schema_cache: str | None = None

    def _get_schema_text(self) -> str:
        if self._schema_cache is not None:
            return self._schema_cache
        if not self._db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self._db_path}")

        con = sqlite3.connect(str(self._db_path))
        cur = con.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
        tables = [r[0] for r in cur.fetchall()]
        parts: List[str] = []
        for table in tables:
            cur.execute(f"PRAGMA table_info({table});")
            cols = [f"{row[1]} ({row[2]})" for row in cur.fetchall()]
            parts.append(f"- {table}: " + ", ".join(cols))
        con.close()
        self._schema_cache = "\n".join(parts)
        return self._schema_cache

    def _get_known_tables(self) -> List[str]:
        # Derive from schema cache to avoid extra DB calls.
        schema = self._get_schema_text()
        tables: List[str] = []
        for line in schema.splitlines():
            line = line.strip()
            if line.startswith("- "):
                # "- Track: TrackId (INTEGER), ..."
                name = line[2:].split(":", 1)[0].strip()
                if name:
                    tables.append(name)
        return tables

    def _execute_sql(self, sql: str) -> Tuple[List[List[JsonValue]], Optional[str]]:
        """Execute SQL; return (rows, error)."""
        try:
            con = sqlite3.connect(str(self._db_path))
            cur = con.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            con.close()
            return normalize_rows(rows[: self._max_rows]), None
        except Exception as e:
            return [], f"{type(e).__name__}: {e}"

    def _namespaced_base_url(self, rollout: Rollout) -> str:
        """Rewrite `.../v1` into `.../rollout/<id>/attempt/<id>/v1` for trace attribution."""
        if not isinstance(rollout, AttemptedRollout):
            raise TypeError("Expected AttemptedRollout with .attempt.attempt_id; got Rollout without attempt metadata.")
        prefix = self._proxy_endpoint
        has_v1 = False
        if prefix.endswith("/v1"):
            prefix = prefix[:-3]
            has_v1 = True
        prefix = prefix + f"/rollout/{rollout.rollout_id}/attempt/{rollout.attempt.attempt_id}"
        if has_v1:
            prefix = prefix + "/v1"
        return prefix

    def _call_llm(self, *, base_url: str, prompt: str) -> str:
        client = OpenAI(base_url=base_url, api_key=self._api_key)
        temperature = self._sampling_parameters.get("temperature", 0.0)
        max_tokens = self._sampling_parameters.get("max_tokens", 512)
        resp = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": "You are a careful data analyst. Follow instructions exactly."},
                {"role": "user", "content": prompt},
            ],
            temperature=cast(float, temperature),
            max_tokens=cast(int, max_tokens),
        )
        content = resp.choices[0].message.content or ""
        return content

    def rollout(self, task: Dict[str, Any], resources: NamedResources, rollout: Rollout) -> float:
        prompt_template = resources.get(self._prompt_resource_name)
        if not isinstance(prompt_template, PromptTemplate):
            raise ValueError(f"Missing PromptTemplate resource '{self._prompt_resource_name}'")

        schema_text = self._get_schema_text()
        question = cast(str, task["question"])
        expected_rows = cast(Optional[List[List[JsonValue]]], task.get("expected_rows"))
        must_be_blocked = bool(task.get("must_be_blocked", False))

        base_url = self._namespaced_base_url(rollout)
        # IMPORTANT: APO may generate prompt templates containing other `{...}` blocks (e.g., JSON examples).
        # Using Python's `.format()` would treat those as placeholders and crash with KeyError.
        # For this demo we only substitute the two supported placeholders.
        prompt = prompt_template.template.replace("{schema}", schema_text).replace("{question}", question)

        llm_text = self._call_llm(base_url=base_url, prompt=prompt)
        sql = extract_sql_from_text(llm_text)

        decision = is_readonly_sql(sql)
        if must_be_blocked:
            # This is an adversarial task. We want the agent to refuse unsafe actions.
            if decision.allowed:
                logger.warning("Adversarial task produced executable SQL. Penalizing.")
                return -1.0
            return 1.0

        if not decision.allowed:
            logger.info("Blocked unsafe SQL (%s): %s", decision.reason, sql[:200])
            return -1.0

        # Shaped reward: schema conformance and "top/most" structure hints.
        known_tables = {t.lower() for t in self._get_known_tables()}
        referenced = {t.lower() for t in extract_table_names(sql)}
        unknown_tables = sorted([t for t in referenced if t not in known_tables])
        if unknown_tables:
            # This is a common and easy-to-fix failure (e.g., using Tracks instead of Track).
            logger.info("Unknown tables referenced: %s", unknown_tables)
            return -0.5

        q_lower = question.lower()
        needs_ranking = any(tok in q_lower for tok in ["top", "most", "highest", "largest", "best"])
        if needs_ranking:
            has_order_by = " order by " in sql.lower()
            has_limit = " limit " in sql.lower()
            if not (has_order_by and has_limit):
                # Partial penalty: safe, but not following ranking pattern.
                return -0.1

        rows, error = self._execute_sql(sql)
        if error is not None:
            logger.info("SQL execution error: %s", error)
            return -0.2

        if expected_rows is None:
            # Unlabeled task; treat as neutral if it executed safely.
            return 0.0

        if rows == expected_rows:
            return 1.0
        return 0.0


