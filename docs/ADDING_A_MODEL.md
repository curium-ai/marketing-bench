# Adding a model

Every model runs in the same agent (`src/marketing_bench/agent.py`) with the same prompt, tools, budget and grader. Adding a model means telling the harness how to call it and what it costs. Leave the prompts, the tools, the budget in `src/marketing_bench/benchmark.yaml` and the grader unchanged, or the scores stop being comparable.

There are three cases, from least to most work.

## 1. A new model from a provider the harness already supports

The harness reads the provider from the model name's prefix (`providers.provider`):

| Prefix | API | Key |
|---|---|---|
| none or `openai/` | OpenAI Responses API | `OPENAI_API_KEY` |
| `anthropic/` | Anthropic Messages API (`AnthropicResponses`) | `ANTHROPIC_API_KEY` |
| `gemini/` | Google GenAI SDK (`GeminiResponses`) | `GEMINI_API_KEY` |
| `xai/` | xAI Responses API (`CompatibleResponses`) | `XAI_API_KEY` |
| `meta/` | Meta Responses API (`CompatibleResponses`) | `META_API_KEY` |

The only required change is a price. Every call goes through the spend ledger (`experiment_costs.MeteredClient`), and the ledger refuses a model it cannot price. Add the model to `RATES` in `src/marketing_bench/experiment_costs.py`, in USD per million tokens:

```python
RATES = {
    ...
    # (input, cache read, output, cache-write multiplier)
    "anthropic/claude-example-6": (3.0, 0.30, 15.0, 1.25),
}
```

OpenAI models are keyed by their bare name (`"gpt-6-sol"`), and dated snapshots such as `gpt-6-sol-2026-09-01` match their base entry. If the provider bills long prompts at a higher rate, add the threshold and multipliers to `LONG_PROMPT` in the same file.

Then check the setup without calling the model, and run one brand:

```bash
uv run marketing-bench run --brand linear --model anthropic/claude-example-6 --dry-run
uv run marketing-bench run --brand linear --model anthropic/claude-example-6 --grade
```

Every model runs at its provider's default reasoning effort. The CLI sends no effort setting, and the published results depend on that.

## 2. A provider with an OpenAI-compatible Responses API

If the provider serves the Responses API itself (as xAI and Meta do), the OpenAI SDK can call it. In `src/marketing_bench/providers.py`, add the provider's key name and base URL:

```python
PROVIDER_KEYS = {
    ...
    "example": "EXAMPLE_API_KEY",
}

RESPONSES_BASE_URLS = {
    ...
    "example": "https://api.example.com/v1",
}
```

`model_client` then returns a `CompatibleResponses` client for any `example/<model>` name. It strips the prefix before sending the request. Add the key to `.env.example`, add a price as in case 1, and run the dry run.

The API must accept function tools with JSON schemas, `max_output_tokens`, `store: false`, and `include: ["reasoning.encrypted_content"]`, and it must carry the model's reasoning from one turn to the next through the replayed `reasoning` items. A chat-completions endpoint is not enough for that last point; use case 3 instead.

## 3. A provider with its own API

Write an adapter that speaks the Responses interface the agent uses, following `AnthropicResponses` and `GeminiResponses` in `src/marketing_bench/providers.py`. The agent calls `client.responses.create(**kwargs)` once per turn and reads the result as a dict.

What the adapter receives in `kwargs`:

| Key | Meaning |
|---|---|
| `model` | The full name, with its prefix (strip it before calling the provider) |
| `instructions` | The system prompt |
| `input` | The conversation so far, as Responses input items: user messages, the model's `function_call` and `reasoning` items, and `function_call_output` items answering each call |
| `tools` | Function tools: `{"type": "function", "name", "description", "parameters", "strict": true}` |
| `max_output_tokens` | The output limit for this response |
| `parallel_tool_calls` | Whether the model may call several tools at once |
| `timeout` | Seconds left for this call |
| `store`, `include`, `service_tier` | OpenAI settings an adapter can ignore |

What it returns: the dict built by `_response(...)`, with `output` made of `_message(text)` and `_function_call(call_id, name, arguments, truncated)` items, plus one `reasoning` item whose `content` holds whatever the provider needs replayed on the next turn (signed thinking, thought signatures). The `_turns` helper groups the input items into the user, assistant and tool turns a chat-style API takes, and the existing adapters show how to replay the stored `reasoning` content in place of the assistant turn.

Rules every adapter follows, so every model runs under the same conditions:

- Never force a tool call. A turn that offers a single tool already says so in plain text.
- Use the provider's strictest schema mode for tool calls, if it has one. The agent validates every call against the full schema either way.
- Cache the conversation prefix if the provider supports it.
- Report `status: "incomplete"` when the output limit cut the response, and mark a cut-off call with `truncated=True`.
- Report usage: input tokens (cached ones included), cached and cache-written tokens, output tokens, and reasoning tokens inside the output count.
- Let provider errors propagate. `providers.transient` retries timeouts, dropped connections, 408, 409, 429 and 5xx responses (it reads `status_code`), and every other error ends the run as failed.

A minimal adapter:

```python
class ExampleResponses:
    """Example models through Example's own SDK."""

    base_url = "https://api.example.com"

    def __init__(self, api_key: str):
        self.client = example_sdk.Client(api_key=api_key, max_retries=0)
        self.responses = SimpleNamespace(create=self.create)

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs) -> dict:
        messages = []
        for kind, items in _turns(kwargs.get("input") or []):
            ...  # translate user, assistant (replay the stored reasoning content) and tool turns
        reply = self.client.generate(
            model=kwargs["model"].split("/", 1)[1],
            system=kwargs["instructions"],
            messages=messages,
            tools=[...],  # from kwargs["tools"]
            max_tokens=kwargs["max_output_tokens"],
            timeout=kwargs.get("timeout"),
        )
        truncated = reply.stop_reason == "max_tokens"
        output = [
            {"type": "reasoning", "summary": [], "content": reply.native_turn},
            *[_message(part.text) for part in reply.text_parts],
            *[_function_call(c.id, c.name, c.arguments, truncated) for c in reply.tool_calls],
        ]
        usage = reply.usage
        return _response(
            reply.id, reply.model, truncated, output, usage.input_tokens, usage.cached_tokens,
            usage.cache_write_tokens, usage.output_tokens, usage.reasoning_tokens,
        )
```

Register it in `providers.py`:

```python
PROVIDER_KEYS = {..., "example": "EXAMPLE_API_KEY"}
CLIENTS = {"anthropic": AnthropicResponses, "gemini": GeminiResponses, "example": ExampleResponses}
```

Add the SDK to `pyproject.toml`, the key to `.env.example`, and a price to `RATES`.

## Running the validation split

Run each validation brand three times and grade every run:

```bash
uv run marketing-bench run --split validation --model example/example-model --runs 3 --grade
uv run marketing-bench summarize runs/example--example-model --output results/example-model
```

Nine audits at the paper's budget cost roughly what nine audits of a comparable frontier model cost ($2 to $9 each for the agent), plus about $0.62 each for grading. `--spend-cap` bounds each run.

A run that ends with a status other than `completed` (a refused request, spent credits) is not graded. Fix the cause and run that brand again: the CLI skips run folders that already hold a `run.json`, so delete the failed folder first.

## What to submit

To have a model added to the results table, send:

1. The model's exact name and version, its provider, and the API used.
2. The code change (the `RATES` entry and any adapter), as a pull request.
3. The validation runs: the whole `runs/<model>/` folder, compressed. Each run folder holds `run.json`, `report.json`, `transcript.jsonl`, `evidence/`, `judging/` and `scores.json`.
4. The `summarize` output for those runs.
5. The commit of this repository the runs used.

The maintainers run the private test set with the same harness and add the result to the table. Contact: Curium AI (https://curium.ai).
