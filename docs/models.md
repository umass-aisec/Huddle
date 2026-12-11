# Models

`--model NAME` looks up `NAME` in [configs/models.json](../configs/models.json) (or the file given with
`--models`). Each entry names a backend (`type`), the provider's model id, and request settings. A value written as
`${VAR}` is read from the environment variable `VAR` when the model is first called, so keys never go in the file.

## The paper's models

| Name | Provider | Key | Paper settings |
|---|---|---|---|
| `gpt6-astra` | OpenAI | `OPENAI_API_KEY` | reasoning effort medium |
| `gpt5.6-luna` | OpenAI | `OPENAI_API_KEY` | reasoning effort medium, 8,000 tokens |
| `gemini4-argon` | Google | `GEMINI_API_KEY` | reasoning effort medium, 20,000 tokens |
| `gemini-3.5-flash-lite` | Google | `GEMINI_API_KEY` | reasoning effort medium |
| `sonnet-4-6` | Anthropic | `ANTHROPIC_API_KEY` | provider defaults |
| `grok4.3` | xAI | `XAI_API_KEY` | provider defaults |
| `qwen38-27b` | any OpenAI-compatible server | `QWEN_BASE_URL`, `QWEN_MODEL`, `QWEN_API_KEY` | reasoning effort medium, 8,000 tokens |

Temperature is the provider default everywhere. The token limit is 2,000 unless the table says otherwise (it is the
reply budget; Gemini's thinking budget is added on top). In the paper, these models were reached through
institutional Azure and Foundry gateways; the public endpoints above serve the same models.

## Adding a model

Add an entry and pass its name to `--model`:

```jsonc
// an OpenAI-compatible server: vLLM, SGLang, Ollama, OpenRouter, Together, ...
"my-vlm": {
  "type": "openai",
  "base_url": "http://localhost:8000/v1",
  "model": "Qwen/Qwen3-VL-8B-Instruct",
  "api_key": "EMPTY",
  "max_tokens": 4000
},
// a hosted model of a supported provider
"gpt-new":    {"type": "openai",       "model": "gpt-...",    "api_key": "${OPENAI_API_KEY}", "token_param": "max_completion_tokens"},
"claude-new": {"type": "anthropic",    "model": "claude-...", "api_key": "${ANTHROPIC_API_KEY}"},
"gemini-new": {"type": "google_genai", "model": "gemini-...", "api_key": "${GEMINI_API_KEY}"},
// a transformers checkpoint run in this process (pip install -e ".[local]"; needs a GPU)
"local-vlm":  {"type": "local_hf",     "repo_id": "Qwen/Qwen3-VL-8B-Instruct", "max_tokens": 1500}
```

Fields:

| Field | Meaning |
|---|---|
| `type` | `openai`, `azure`, `anthropic`, `anthropic_foundry`, `google_genai`, `local_hf`, `hf_inference_api` |
| `model` | the provider's model id (`local_hf`: `repo_id`) |
| `api_key` | the key, normally `"${SOME_ENV_VAR}"` |
| `base_url` | the endpoint (`openai`: anything but OpenAI itself; `anthropic_foundry`: required) |
| `max_tokens` | reply budget (default: the environment config's, 2000) |
| `token_param` | `openai` only: `max_tokens` (default) or `max_completion_tokens` (newer OpenAI models) |
| `reasoning_effort` | passed to the provider (`low`, `medium`, `high`, ...); omit for the default |
| `temperature` | a number, or omit for the provider default |
| `azure_endpoint`, `api_version` | `azure` only |

The model must accept an image with a text prompt, and reply with a JSON object (code fences and text around it
are tolerated). In HUDDLE, and in the bedroom and hospital, a reply without one is asked for again up to twice. If
it still has none, or if any Open Deliberation reply in the kitchen or living room has none, the run stops with an
error and writes no trace for that case.

## A new provider or your own policy

Anything with this method works as a model:

```python
def generate(self, image_path, system_prompt, user_prompt, temperature=None) -> str: ...
```

`image_path` is one path (or a list of paths). Either register it for a run:

```python
from huddle import model_client, run
model_client.use_client(MyClient())
run.run("hospital", "huddle", "patch_hold", model="my-client")
```

or add a class and a `type` branch to `build_model_client` in `huddle/model_client.py`. To have token usage
recorded in traces, set `self.last_usage = {"prompt_tokens": ..., "completion_tokens": ...}` after each call.
