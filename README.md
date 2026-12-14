# Marketing-Bench

Marketing-Bench measures how well an agent audits a brand's website: it must detect the issues introduced into a snapshot of a real brand site and correct them. Read the [paper](https://arxiv.org/abs/2611.32012) for how the benchmark was built and for results.

- Dataset (train and validation splits): [`CuriumAI/Marketing-Bench`](https://huggingface.co/datasets/CuriumAI/Marketing-Bench)
- The test set stays private. To evaluate a model on it, contact [Curium AI](https://curium.ai).

## Install

Python 3.11.5 or later and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/curium-ai/marketing-bench
cd marketing-bench
uv sync
```

Download the dataset into `data/`:

```bash
uvx --from huggingface_hub hf download CuriumAI/Marketing-Bench --repo-type dataset --local-dir data
```

Set the API keys. Copy `.env.example` to `.env` and fill in the keys you need, or export them in your shell; variables already in the environment take precedence, and the program never prints a key.

| Variable | Needed for |
|---|---|
| `OPENAI_API_KEY` | The grader, and OpenAI models |
| `PARALLEL_API_KEY` | The agent's `web_search` tool ([Parallel Search API](https://docs.parallel.ai/search/search-quickstart)) |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`, `META_API_KEY` | Models from those providers |

```bash
uv run marketing-bench doctor
```

`doctor` reports which keys are set (never their values), the default models and the tasks it finds.

## Quickstart

Check that a task loads, with no model call:

```bash
uv run marketing-bench run --brand linear --dry-run
```

Run the agent on one brand and grade the run:

```bash
uv run marketing-bench run --brand linear --model gpt-6-sol --grade
```

Run a whole split three times, as the paper did, and summarize:

```bash
uv run marketing-bench run --split validation --model anthropic/claude-opus-5-5 --runs 3 --grade
uv run marketing-bench summarize runs/ --output results/validation
```

Runs land in `runs/<model>/<brand>/run-<n>/`. Each holds the agent's `report.json`, its transcript and archived sources, the grader's `judging/` folder and `scores.json`. `summarize` prints detected and corrected shares per model, averaged over runs and then brands, with each family's corrected share.

Model names without a prefix are OpenAI models (`gpt-6-sol`). Other providers take a prefix: `anthropic/claude-opus-5-5`, `gemini/gemini-4-argon`, `xai/grok-4.7`, `meta/muse-wonder-1.0`. `MARKETING_BENCH_MODEL` sets the default.

Other commands:

| Command | What it does |
|---|---|
| `marketing-bench list` | List the brands and their splits |
| `marketing-bench grade RUN...` | Grade finished runs |
| `marketing-bench score RUN...` | Re-score graded runs from their saved judgments, offline |
| `marketing-bench serve --brand B` | Serve a brand's test site on localhost to browse it |
| `marketing-bench baseline oracle --brand B --output DIR` | Score the answer key against itself with no model call (must score 100%) |
| `marketing-bench baseline nop --brand B --output DIR` | Score an empty report (must score 0%) |

`--data DIR` (before the command) or `MARKETING_BENCH_DATA` points at a dataset folder other than `./data`.

## Adding a model

Every model runs with the same prompt, tools, budget and grader, so adding one only means telling the harness how to call it and what it costs.

| Your model comes from | What to add |
|---|---|
| OpenAI, Anthropic, Google, xAI or Meta | Its price in `RATES` (`src/marketing_bench/experiment_costs.py`) |
| A provider with an OpenAI-compatible Responses API | Its key name and base URL in `src/marketing_bench/providers.py`, plus a price |
| A provider with its own API | An adapter in `src/marketing_bench/providers.py`, plus a price |

Then run the validation split three times and summarize:

```bash
uv run marketing-bench run --split validation --model <provider>/<model> --runs 3 --grade
uv run marketing-bench summarize runs/ --output results/<model>
```

To get a model scored on the private test set, open a pull request with the code change and attach the validation runs and their summary.

**[Step-by-step guide: adding a model](docs/ADDING_A_MODEL.md)**

## Citation

```bibtex
@misc{balaji2026marketingbench,
  title         = {Marketing-Bench: Evaluating Frontier Models and Agents on Real-World Marketing Capabilities},
  author        = {Sumanth Balaji and Siddharth Gupta and Ameet Deshpande and Vishvak Murahari and Karthik Narasimhan},
  year          = {2026},
  eprint        = {2611.32012},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.32012}
}
```

## License

Code: MIT (see `LICENSE`). Copyright 2026 Curium AI.

Data: the dataset has its own license. Its answer keys, introduced edits and manifest are released under CC BY-NC 4.0, and the cached site pages and archived sources remain their owners' property; see the dataset card and its `LICENSE` file.
