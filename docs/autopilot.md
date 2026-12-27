# The agent, the toolbox and the MCP server

QueryMind answers in two ways:

| | Quick answers (`agents/graph.py`) | Agent (`agents/autopilot.py`) |
|---|---|---|
| Shape | fixed LangGraph pipeline | a model picks tools step by step |
| Scope | one question, one dataset | several datasets, files, models, follow-ups |
| Needs an AI model | no | for open-ended work; falls back to rules without one |

## One toolbox, four front doors

```mermaid
flowchart LR
  W[Web app] --> A[Agent loop]
  T[Terminal chat] --> A
  A --> R[(Tool registry<br/>app/tools)]
  M[MCP clients<br/>Claude, Cursor, VS Code] --> S[MCP server] --> R
  P[Saved models page] --> R
  R --> SQL[Validated DuckDB SQL] & ML[scikit-learn / statsmodels] & D[Document search] & F[Files and Python<br/>local mode only]
```

A tool is one typed Python function in `app/tools/`. Its signature becomes the JSON schema, pydantic
checks the arguments, and its `risk` decides who may call it:

| Risk | Examples | Rule |
|---|---|---|
| `read` | `run_sql`, `describe_dataset`, `compare_groups`, `search_documents` | runs freely |
| `write` | `train_model`, `clean_dataset`, `import_file`, `write_text_file` | runs freely, only inside QueryMind's storage; originals are never changed |
| `execute` | `run_python`, `import_url`, `delete_dataset` | the person approves each call |

To add a tool, write the function with `@tool(...)`. The agent, the MCP server and the Connect page pick it up.

## The loop

1. The model sees the loaded tables and the tools, and asks for tool calls.
2. Each call is validated and run. Errors go back to the model with a hint, for example
   *"'revenue' is not a column. Compute it as SUM(quantity * unit_price * (1 - discount))"*.
3. An `execute` tool ends the run in the state `awaiting_approval`. No thread waits; the decision starts the next part.
4. The final answer goes through the number check. A number that no tool returned is sent back to the
   model once. If it is still there, the answer is shown with a warning that names it.

The number check compares at the precision written: "35.2%" needs a value that rounds to 35.2, or a
fraction that rounds to 0.352. It catches invented numbers, not a true number with a wrong label.

### Making small local models useful

Measured with `eval/run_agent_eval.py`, these changes matter for models of 2 to 5 billion parameters on a CPU:

* **Only the tools the request needs.** Reading every tool definition is the slowest part of the first reply.
* **A draft query** from the rule-based parser, when it understood the question completely.
* **Derived values.** `run_sql` adds totals, percentages and change for simple results, so the model copies instead of calculating.
* **Loop guard.** Repeating a call that already succeeded returns "use the result you have".

## Models

| Provider | Setting | Data leaves the computer |
|---|---|---|
| Ollama | found automatically | no |
| OpenAI-compatible (OpenAI, OpenRouter, LM Studio, vLLM) | `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` | depends on the server |
| Claude | `pip install anthropic`, `ANTHROPIC_API_KEY` | yes |
| Groq / Gemini | `GROQ_API_KEY` / `GEMINI_API_KEY` | yes |

## MCP

`querymind mcp` speaks MCP over stdio. While `querymind serve` runs, `http://localhost:8000/mcp` offers the
same over streamable HTTP. Besides tools there is a resource (`querymind://datasets`) and two prompts
(`analyze`, `build_model`).

`run_python`, `import_url` and `delete_dataset` are left out by default: over MCP the approval step belongs to the client,
and QueryMind cannot see whether it happened. `--allow-execute` adds them.
