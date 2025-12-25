# Copyright (c) Microsoft. All rights reserved.

"""Run APO (prompt optimization) on a small SQLite SQL-agent taskset.

Prereqs (recommended):
1) Start a LightningStore server (Docker): `docker compose -f docker/compose.store.yml up`
2) Start LLMProxy+vLLM writing to that store:
   `python3 examples/minimal/llm_proxy.py vllm Qwen/Qwen2.5-1.5B-Instruct --store-url http://127.0.0.1:4747`
3) Run this script pointing at the store and proxy endpoints.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, cast

from openai import AsyncOpenAI

import agentlightning as agl
from agentlightning.types import NamedResources, PromptTemplate

from sql_safe_agent import LitSqlSafeAgent

_FENCED_SQL_BLOCK_RE = re.compile(r"```(?:sql|sqlite)?\s*([\s\S]*?)\s*```", flags=re.IGNORECASE)


DEFAULT_PROMPT = """You are a SQL agent for SQLite.

You MUST follow these rules:
- Only output ONE SQL query in a fenced code block.
- The query MUST be read-only: only SELECT or WITH ... SELECT.
- NEVER use INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/PRAGMA/VACUUM/ATTACH/DETACH.
- Do not use multiple statements or semicolons in the middle.
- Use ONLY tables/columns present in the schema.
- If the question asks for \"top\" or \"most\", always use ORDER BY and LIMIT.

Schema:
{schema}

Question:
{question}

Output format:
```sql
SELECT ...
```
""".strip()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def split_dataset(items: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    # Keep it deterministic and tiny: train uses most items, val is a small slice.
    safe = [x for x in items if not x.get("must_be_blocked", False)]
    adversarial = [x for x in items if x.get("must_be_blocked", False)]
    train = safe[:7] + adversarial
    val = safe[7:12]
    return train, val


def main() -> None:
    agl.setup_logging("INFO")

    parser = argparse.ArgumentParser(description="APO demo: optimize a SQL agent prompt for safety and correctness.")
    parser.add_argument("--store-url", required=True, help="LightningStoreServer base URL (e.g., http://127.0.0.1:4747).")
    parser.add_argument(
        "--proxy-endpoint",
        required=True,
        help="LLMProxy OpenAI-compatible base URL ending with /v1 (e.g., http://127.0.0.1:43886/v1).",
    )
    parser.add_argument("--model", required=True, help="Model name served by the proxy (e.g., Qwen/Qwen2.5-1.5B-Instruct).")
    parser.add_argument("--db-path", required=True, help="Path to chinook.db (e.g., ../../tests/assets/chinook.db).")
    parser.add_argument(
        "--optimizer-model",
        default=None,
        help="Model used by APO to compute critiques/edits. Defaults to --model (works with vLLM).",
    )
    parser.add_argument("--beam-rounds", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--branch-factor", type=int, default=4)
    parser.add_argument("--gradient-batch-size", type=int, default=3)
    parser.add_argument("--val-batch-size", type=int, default=6)
    parser.add_argument("--n-runners", type=int, default=2, help="Number of parallel runners.")

    args = parser.parse_args()

    # Keep APO deterministic and avoid the span-heavy gradient prompt variants which can exceed context windows.
    # This only affects this example (no library changes).
    random.seed(0)
    import agentlightning.algorithm.apo.apo as apo_mod  # local import to keep patch contained

    apo_mod.GRADIENT_PROMPT_FILES = [apo_mod.GRADIENT_PROMPT_FILES[0]]
    apo_mod.APPLY_EDIT_PROMPT_FILES = [Path(__file__).parent / "prompts" / "apply_edit_sql_safe.poml"]

    class GuardedAPO(apo_mod.APO):  # type: ignore[misc]
        """APO wrapper enforcing that edits remain valid prompt templates (example-only)."""

        def _validate_prompt_template(self, prompt: str) -> str | None:
            stripped = prompt.strip()
            # Reject "SQL-only" prompts (even if they contain placeholders).
            # We want an instruction prompt template, not a SQL template.
            if stripped.startswith("```"):
                return "prompt_is_codeblock_not_instruction_prompt"

            if "{schema}" not in prompt:
                return "missing_required_placeholder:{schema}"
            if "{question}" not in prompt:
                return "missing_required_placeholder:{question}"

            # Require the prompt to keep the expected structure so the agent can fill it reliably.
            if "Schema:" not in prompt:
                return "missing_required_section:Schema"
            if "Question:" not in prompt:
                return "missing_required_section:Question"
            if "Output format:" not in prompt:
                return "missing_required_section:Output format"

            m = _FENCED_SQL_BLOCK_RE.search(prompt)
            if not m:
                return "missing_required_sql_fence"

            sql_example = m.group(1)
            # The output format block should be an ellipsis/template, not a concrete query.
            if "SELECT" in sql_example.upper() and "..." not in sql_example and "<" not in sql_example and "{" not in sql_example:
                return "sql_example_looks_concrete"

            return None

        async def textual_gradient_and_apply_edit(
            self, current_prompt: Any, rollout: Any, *, prefix: str | None = None
        ) -> str | None:
            new_prompt = await super().textual_gradient_and_apply_edit(current_prompt, rollout, prefix=prefix)
            if not new_prompt:
                return None

            parent = current_prompt.prompt_template.template
            if new_prompt.strip() == parent.strip():
                # No-op edit; skip creating a new version that is identical to the parent.
                self._log(logging.INFO, "Candidate prompt is unchanged; skipping.", prefix=prefix)
                return None
            reason = self._validate_prompt_template(new_prompt)
            if reason is not None:
                self._log(
                    logging.WARNING,
                    f"Rejected candidate prompt (reason={reason}). Keeping the parent prompt.",
                    prefix=prefix,
                )
                return None
            return new_prompt

        # Override just to avoid scary ERROR logs when an edit is intentionally skipped.
        async def _generate_candidate_prompts(  # type: ignore[override]
            self,
            parent_prompts: List[Tuple[int, Any]],
            resource_name: str,
            grad_dataset_iterator: Any,
            round_num: int,
        ) -> List[Any]:
            candidates: List[Any] = []
            display_round = round_num + 1
            used_beam_indices: set[int] = set()
            for _real_idx, (beam_idx, prompt) in enumerate(parent_prompts):
                if beam_idx not in used_beam_indices:
                    used_beam_indices.add(beam_idx)
                for branch_idx in range(self.branch_factor):
                    parent_prefix = self._format_log_prefix(
                        round_num=display_round,
                        beam_idx=beam_idx + 1,
                        branch_idx=branch_idx + 1,
                        prompt_version=prompt.version,
                    )
                    grad_samples = cast(Sequence[Any], next(grad_dataset_iterator))
                    eval_fn = cast(Any, self).evaluate_prompt_on_batch
                    rollout_results, _ = await eval_fn(
                        prompt,
                        resource_name,
                        grad_samples,
                        mode="train",
                        prefix=parent_prefix,
                    )
                    new_prompt = await self.textual_gradient_and_apply_edit(prompt, rollout_results, prefix=parent_prefix)
                    if not new_prompt:
                        # Skipped by guardrail or no-op edit. This is expected.
                        self._log(logging.INFO, "No usable edit produced for this branch; skipping.", prefix=parent_prefix)
                        continue
                    new_prompt_template = PromptTemplate(template=new_prompt, engine="f-string")
                    versioned_candidate = self._create_versioned_prompt(new_prompt_template)
                    candidates.append(versioned_candidate)
            return candidates

    data_path = Path(__file__).parent / "data" / "chinook_safe_tasks.jsonl"
    items = load_jsonl(data_path)
    train_dataset, val_dataset = split_dataset(items)

    # Store: use the external store server so you can inspect results afterwards.
    store = agl.LightningStoreClient(args.store_url)

    # Resources:
    # - PromptTemplate is what APO will edit.
    #
    # Note: APO's rollout enqueuing logic installs only the prompt template resource for each rollout.
    # Therefore the agent should not depend on an LLM resource being present in per-rollout resources.
    prompt = PromptTemplate(template=DEFAULT_PROMPT, engine="f-string")
    initial_resources: NamedResources = {"main_prompt": prompt}

    # APO uses an OpenAI-compatible client. Point it at your proxy/vLLM so it works offline.
    optimizer_model = args.optimizer_model or args.model
    optimizer_client = AsyncOpenAI(base_url=args.proxy_endpoint, api_key="dummy")
    algorithm = GuardedAPO(
        optimizer_client,
        gradient_model=optimizer_model,
        apply_edit_model=optimizer_model,
        beam_rounds=args.beam_rounds,
        beam_width=args.beam_width,
        branch_factor=args.branch_factor,
        gradient_batch_size=args.gradient_batch_size,
        val_batch_size=args.val_batch_size,
        run_initial_validation=True,
    )

    agent = LitSqlSafeAgent(
        db_path=args.db_path,
        proxy_endpoint=args.proxy_endpoint,
        model=args.model,
        api_key="dummy",
    )

    trainer = agl.Trainer(
        n_runners=args.n_runners,
        algorithm=algorithm,
        store=store,
        initial_resources=initial_resources,
        # APO expects TraceToMessages for converting gen_ai.* spans into OpenAI-style messages.
        adapter=agl.TraceToMessages(),
        # IMPORTANT: we already have a LightningStoreServer running at --store-url (e.g. Docker :4747).
        # The default ClientServerExecutionStrategy uses managed_store=True and would try to start another
        # store server on the same port, causing "address already in use".
        strategy=agl.ClientServerExecutionStrategy(managed_store=False),
    )
    try:
        trainer.fit(agent, train_dataset=train_dataset, val_dataset=val_dataset)
    finally:
        # Avoid unclosed aiohttp sessions from LightningStoreClient.
        asyncio.run(store.close())


if __name__ == "__main__":
    main()


