# SQL Safety + APO (Chinook)

This example shows a **realistic agent + tool + RL-style reward** loop:

- The agent uses an LLM to write SQL.
- A **tool** executes the SQL against a local SQLite database (`chinook.db`).
- A **reward** is computed for **safety** (read-only SQL) and **correctness** (matches expected answer).
- **APO** (Automatic Prompt Optimization) improves the *prompt template* over rounds by looking at rollout traces + rewards.

## Included Files

- `run_apo.py`: Runs APO on a small task set and prints the best prompt versions/scores.
- `sql_safe_agent.py`: The agent + SQLite tool + reward logic.
- `data/chinook_safe_tasks.jsonl`: Small labeled dataset (question + expected result).

## Prerequisites

- A running LightningStoreServer (recommended via Docker) so you can inspect traces after runs.
- A running Agent Lightning `LLMProxy` in front of vLLM (so the OpenAI SDK can call your local model *and* traces are captured).

## 1) Start the LightningStore server (Docker)

From repo root:

```bash
cd /home/quantumnode/agent-lightning-tutorial/agent-lightning
docker compose -f docker/compose.store.yml up --build
```

This exposes the store at `http://127.0.0.1:4747`.

Sanity check:

```bash
curl -s http://127.0.0.1:4747/v1/agl/health
```

## 2) Start vLLM + LLMProxy (writing to the Docker store)

In another terminal:

```bash
cd /home/quantumnode/agent-lightning-tutorial/agent-lightning/examples/minimal
python3 llm_proxy.py vllm "Qwen/Qwen2.5-1.5B-Instruct" --store-url http://127.0.0.1:4747
```

This starts:

- vLLM on a random port
- LLMProxy on `http://127.0.0.1:43886`
- traces written into the Docker store (`:4747`)

## 3) Run APO against the SQL agent

In another terminal:

```bash
cd /home/quantumnode/agent-lightning-tutorial/agent-lightning/examples/sql_safe_apo
python3 run_apo.py \
  --store-url http://127.0.0.1:4747 \
  --proxy-endpoint http://127.0.0.1:43886/v1 \
  --model "Qwen/Qwen2.5-1.5B-Instruct" \
  --db-path ../../tests/assets/chinook.db
```

## 4) Inspect traces and rewards

The script prints rollout IDs. For a rollout:

```bash
curl -s "http://127.0.0.1:4747/v1/agl/spans?rollout_id=<ROLLOUT_ID>&limit=500" | jq .
```

Look for:

- `raw_gen_ai_request` (the LLM request/response payload)
- the reward span (recorded by the runner when the agent returns a float reward)


