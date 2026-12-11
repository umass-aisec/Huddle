"""Model backends.

``ModelClient.generate(image_path, system_prompt, user_prompt, temperature)`` takes one local image (or a list) and
returns the model's text. Each backend builds its own request; nothing else in the code knows which provider is used.

Backends (the ``type`` of an entry in configs/models.json):

* ``openai``            -- any OpenAI-compatible chat-completions API: OpenAI, xAI (Grok), a vLLM or SGLang server,
                           OpenRouter, ... (``azure_openai`` is accepted as an older name for it)
* ``azure``             -- Azure OpenAI deployments
* ``anthropic``         -- the Anthropic API (``base_url`` optional); ``anthropic_foundry`` for Claude on Microsoft Foundry
* ``google_genai``      -- the Gemini API through the google-genai SDK
* ``local_hf``          -- a transformers checkpoint run in this process
* ``hf_inference_api``  -- Hugging Face Inference Providers

A string value written as ``${NAME}`` is read from the environment variable NAME when the client is built, so API
keys never need to be in the file. To add a provider, write one class with a ``generate`` method and one branch in
``build_model_client``; or call ``use_client(my_client)`` from your own script.
"""

import base64
import os
import re
import time
from typing import Any, Dict, List, Optional, Protocol, Union

from openai import AzureOpenAI, OpenAI

from .utils import _get_config_value

DEFAULT_MAX_TOKENS = 800

ImagePathArg = Union[str, List[str]]


def _normalize_image_paths(image_path: ImagePathArg) -> List[str]:
    if isinstance(image_path, (list, tuple)):
        return list(image_path)
    return [image_path]


def _to_data_url(path: str) -> str:
    mime = "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _image_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# Gemini spends its reasoning on a token "thinking budget" rather than an
# effort level, so the shared ``reasoning_effort`` names are mapped to
# budgets here. -1 = let the model decide ("dynamic"); 0 = thinking off.
# Used when a run sets no reasoning_effort: Gemini would otherwise think
# dynamically, with no predictable ceiling to budget the answer around.
_GEMINI_DEFAULT_THINKING = 1024

_GEMINI_THINKING_BUDGETS = {
    "none": 0,
    "minimal": 512,
    "low": 1024,
    "medium": 4096,
    "high": 16384,
    "xhigh": 32768,
    "max": -1,
}


def _stringify_chat_content(content: Any) -> str:
    """Normalize chat-completions ``message.content`` to a stripped string.

    The OpenAI SDK returns ``None`` when a reasoning model spends the whole
    ``max_completion_tokens`` budget before emitting visible text, and some
    providers return a list of typed parts instead of a bare string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            else:
                text = getattr(item, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts).strip()
    return str(content).strip()


def _with_latency(usage: Optional[Dict[str, Any]], start: float) -> Dict[str, Any]:
    """``usage`` plus ``latency_ms``: wall time of the API request started at ``start`` (``time.perf_counter()``).
    It counts the SDK's own retries inside the request, not our retry waits; summed like the token counts."""
    return {**(usage or {}), "latency_ms": round((time.perf_counter() - start) * 1000)}


def _chat_usage(response: Any) -> Optional[Dict[str, Any]]:
    """Token usage of an OpenAI-style chat completion: prompt (of which cached), completion (of which reasoning).
    Kept on the client as ``last_usage`` so callers that want costs can record them; nothing else reads it."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    pdet = getattr(usage, "prompt_tokens_details", None)
    cdet = getattr(usage, "completion_tokens_details", None)
    return {"prompt_tokens": getattr(usage, "prompt_tokens", None),
            "cached_tokens": getattr(pdet, "cached_tokens", None) if pdet is not None else None,
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": getattr(cdet, "reasoning_tokens", None) if cdet is not None else None}


def _gemini_usage(response: Any) -> Optional[Dict[str, Any]]:
    """The same fields from a google-genai response's ``usage_metadata``."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    return {"prompt_tokens": getattr(usage, "prompt_token_count", None),
            "cached_tokens": getattr(usage, "cached_content_token_count", None),
            "completion_tokens": getattr(usage, "candidates_token_count", None),
            "reasoning_tokens": getattr(usage, "thoughts_token_count", None)}


def _anthropic_usage(response: Any) -> Optional[Dict[str, Any]]:
    """The same fields from an Anthropic Messages response. Anthropic's ``input_tokens`` excludes cache reads and
    writes, so they are added back to make ``prompt_tokens`` the whole prompt; thinking is inside ``output_tokens``."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
    return {"prompt_tokens": (getattr(usage, "input_tokens", None) or 0) + cache_read + cache_write,
            "cached_tokens": cache_read,
            "completion_tokens": getattr(usage, "output_tokens", None),
            "reasoning_tokens": None}


def _extract_chat_completion_text(response: Any) -> str:
    """Join the visible text of an OpenAI-style chat completion.

    Mirrors ``_extract_anthropic_text``: an empty body is an error, with a
    specific message when the model hit the token cap while reasoning.
    """
    choice = response.choices[0]
    message = choice.message
    refusal = getattr(message, "refusal", None)
    if refusal:
        raise RuntimeError(f"Chat completion refused: {refusal}")
    text = _stringify_chat_content(getattr(message, "content", None))
    if text:
        return text

    finish_reason = getattr(choice, "finish_reason", None)
    usage = getattr(response, "usage", None)
    usage_hint = ""
    if usage is not None:
        completion = getattr(usage, "completion_tokens", None)
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
        if completion is not None:
            usage_hint = f" completion_tokens={completion}"
            if reasoning is not None:
                usage_hint += f" reasoning_tokens={reasoning}"

    if finish_reason in ("length", "max_tokens"):
        raise RuntimeError(
            "Chat completion contained no text: the reply hit max_tokens while "
            "reasoning. Lower vllm.<model>.reasoning_effort in the config."
            + (f" ({usage_hint.strip()})" if usage_hint else "")
        )
    raise RuntimeError(
        f"Chat completion contained no text (finish_reason={finish_reason!r}{usage_hint})."
    )


def _extract_anthropic_text(response: Any) -> str:
    """Join the ``text`` blocks of an Anthropic response.

    Thinking-capable models (Claude Opus 5, Sonnet 4.6) emit one or more
    ``thinking``/``redacted_thinking`` blocks *before* the visible answer, so
    ``content[0]`` is not necessarily the reply.
    """
    blocks = getattr(response, "content", None) or []
    text = "".join(
        block.text for block in blocks if getattr(block, "type", None) == "text"
    ).strip()
    if text:
        return text

    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "max_tokens":
        raise RuntimeError(
            "Anthropic response contained no text: the reply hit max_tokens while "
            "thinking. Raise vllm.<model>.max_tokens in the config."
        )
    raise RuntimeError(
        f"Anthropic response contained no text block (stop_reason={stop_reason!r})."
    )


def _extract_gemini_text(response: Any) -> str:
    """Visible text of a google-genai ``generate_content`` response.

    ``response.text`` is ``None`` when the only candidate has no text part
    -- a safety block, or the token budget spent entirely on thinking --
    so mirror the other extractors and raise a specific error.
    """
    candidates = getattr(response, "candidates", None) or []
    finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    text = (getattr(response, "text", None) or "").strip()

    # Check truncation *before* returning text: Gemini still returns the
    # partial answer it managed to emit, and handing that to the caller
    # surfaces as an unterminated-string JSON error far from the cause.
    if finish_reason is not None and "MAX_TOKENS" in str(finish_reason):
        usage = getattr(response, "usage_metadata", None)
        spent = getattr(usage, "thoughts_token_count", None) if usage is not None else None
        raise RuntimeError(
            "Gemini reply hit max_output_tokens"
            + (f" after {spent} thinking tokens" if spent else "")
            + ". Raise vllm.<model>.max_tokens or lower vllm.<model>.reasoning_effort."
        )
    if text:
        return text

    feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(feedback, "block_reason", None) if feedback is not None else None
    if block_reason:
        raise RuntimeError(f"Gemini blocked the prompt (block_reason={block_reason!r}).")

    raise RuntimeError(
        f"Gemini response contained no text (finish_reason={finish_reason!r})."
    )


def _parse_temperature(value: Any) -> Optional[float]:
    """Return None to use the model's default temperature."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "default":
        return None
    return float(value)


def _parse_reasoning_effort(value: Any) -> Optional[str]:
    """Return None to use the model's default reasoning effort.

    The accepted levels differ by provider -- Anthropic takes ``low``,
    ``medium``, ``high``, ``xhigh``, ``max``; OpenAI-compatible backends take
    ``none``, ``minimal``, ``low``, ``medium``, ``high``, ``xhigh`` -- so the
    level is passed through and validated by the provider rather than against
    a list here that would go stale.
    """
    if value is None:
        return None
    effort = str(value).strip().lower()
    if not effort or effort == "default":
        return None
    return effort


def _get_model_name(args) -> str:
    """Return the selected model key (CLI ``--model``, default ``claude``)."""
    return str(_get_config_value(args, "model", "claude")).strip().lower()


def _get_vllm_cfg(args) -> Dict[str, Any]:
    """Resolve the active model's config under ``vllm.<model_name>``.

    A top-level ``max_tokens`` in the config applies to every model; a
    ``max_tokens`` inside one model's entry overrides it for that model."""
    vllm_section = _get_config_value(args, "vllm", {}) or {}
    model_name = _get_model_name(args)
    model_cfg = vllm_section.get(model_name)
    if model_cfg is None and _CLIENT_OVERRIDE is not None:
        model_cfg = {}                              # a client set with use_client() needs no entry
    if model_cfg is None:
        available = sorted(vllm_section.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available vllm models: {available}")
    global_max_tokens = _get_config_value(args, "max_tokens", None)
    if global_max_tokens is not None and model_cfg.get("max_tokens") is None:
        model_cfg = {**model_cfg, "max_tokens": global_max_tokens}
    return model_cfg


class ModelClient(Protocol):
    def generate(
        self,
        image_path: ImagePathArg,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> str: ...


class AzureOpenAIClient:
    """``type: azure`` -- Azure OpenAI (e.g. GPT deployments)."""

    def __init__(
        self,
        client: AzureOpenAI,
        deployment: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
    ):
        self._client = client
        self._deployment = deployment
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for path in _normalize_image_paths(image_path):
            content.append({"type": "image_url", "image_url": {"url": _to_data_url(path)}})
        request_kwargs: Dict[str, Any] = {
            "model": self._deployment,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "max_completion_tokens": self._max_tokens,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if self._reasoning_effort is not None:
            request_kwargs["reasoning_effort"] = self._reasoning_effort
        start = time.perf_counter()
        response = self._client.chat.completions.create(**request_kwargs)
        self.last_usage = _with_latency(_chat_usage(response), start)
        return _extract_chat_completion_text(response)


class OpenAICompatibleClient:
    """``type: openai`` -- any OpenAI-compatible chat-completions endpoint (set ``base_url`` for anything but
    OpenAI). ``token_param`` names the token-limit field: OpenAI's newer models want ``max_completion_tokens``,
    most other servers take ``max_tokens``."""

    def __init__(
        self,
        client: OpenAI,
        deployment: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
        token_param: str = "max_tokens",
    ):
        self._client = client
        self._deployment = deployment
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._token_param = token_param

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for path in _normalize_image_paths(image_path):
            content.append({"type": "image_url", "image_url": {"url": _to_data_url(path)}})
        request_kwargs: Dict[str, Any] = {
            "model": self._deployment,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            self._token_param: self._max_tokens,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if self._reasoning_effort is not None:
            request_kwargs["reasoning_effort"] = self._reasoning_effort
        start = time.perf_counter()
        response = self._client.chat.completions.create(**request_kwargs)
        self.last_usage = _with_latency(_chat_usage(response), start)
        return _extract_chat_completion_text(response)


class AnthropicClient:
    """``type: anthropic`` (the Anthropic API) and ``type: anthropic_foundry`` (Claude on Microsoft Foundry)."""

    def __init__(
        self,
        client: Any,
        deployment: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
    ):
        self._client = client
        self._deployment = deployment
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        # Anthropic's own convention: images before the text that refers to them.
        content: List[Dict[str, Any]] = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _image_base64(path)},
            }
            for path in _normalize_image_paths(image_path)
        ]
        content.append({"type": "text", "text": user_prompt})
        request_kwargs: Dict[str, Any] = {
            "model": self._deployment,
            "max_tokens": self._max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content}],
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if self._reasoning_effort is not None:
            # Anthropic spells reasoning effort as output_config.effort.
            request_kwargs["output_config"] = {"effort": self._reasoning_effort}
        start = time.perf_counter()
        response = self._client.messages.create(**request_kwargs)
        self.last_usage = _with_latency(_anthropic_usage(response), start)
        return _extract_anthropic_text(response)


class GoogleGenAIClient:
    """``type: google_genai`` -- Gemini through the google-genai SDK; ``model`` is the Gemini model id."""

    def __init__(
        self,
        client: Any,
        deployment: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
    ):
        self._client = client
        self._deployment = deployment
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        from google.genai import types

        # Gemini convention (like Anthropic): images before the text.
        contents: List[Any] = [
            types.Part.from_bytes(data=_read_bytes(path), mime_type="image/png")
            for path in _normalize_image_paths(image_path)
        ]
        contents.append(user_prompt)

        # Gemini counts thinking tokens against max_output_tokens, unlike the
        # other backends where max_tokens budgets the answer alone. Keep the
        # config knob meaning the same thing everywhere -- max_tokens is the
        # *answer* budget -- by capping thinking explicitly and asking for the
        # sum. Without this, a large reasoning_effort silently eats the whole
        # allowance and truncates the reply mid-JSON.
        budget = _GEMINI_THINKING_BUDGETS.get(self._reasoning_effort, _GEMINI_DEFAULT_THINKING)
        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            # AFC is for tool use; we pass no tools, and leaving it on only
            # emits a spurious warning on every call.
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if budget >= 0:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
            config_kwargs["max_output_tokens"] = self._max_tokens + budget
        else:
            # "max" effort = dynamic thinking, so the spend can't be predicted;
            # give a generous multiple of the answer budget instead.
            config_kwargs["max_output_tokens"] = max(self._max_tokens * 8, 8192)
        if temperature is not None:
            config_kwargs["temperature"] = temperature

        start = time.perf_counter()
        response = self._client.models.generate_content(
            model=self._deployment,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        self.last_usage = _with_latency(_gemini_usage(response), start)
        return _extract_gemini_text(response)


def render_chat_prompt(processor, system_prompt: str, user_prompt: str, n_images: int) -> str:
    """The prompt text of a local model: the system turn, then the images and the text in the user turn.

    The system turn goes in as a list of parts. A few chat templates (Gemma 4 E4B) cannot read that and print the
    list as Python text, ``[{'type': 'text', ...}]``; for those the system turn goes in as a plain string. Templates
    that read both (Qwen3-VL, Gemma 4 12B) keep the list form, so their prompts are unchanged."""

    def messages(system_content: Any) -> List[Dict[str, Any]]:
        return [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": user_prompt}],
            },
        ]

    text = processor.apply_chat_template(
        messages([{"type": "text", "text": system_prompt}]), add_generation_prompt=True, tokenize=False
    )
    if "{'type': 'text'" in text:
        text = processor.apply_chat_template(messages(system_prompt), add_generation_prompt=True, tokenize=False)
    return text


class LocalHFClient:
    """``type: local_hf`` -- runs a transformers checkpoint in-process, no
    HTTP. Loads once (in ``__init__``, called once per run by
    ``build_model_client``) and reuses the same model/processor for every
    call. ``cache_dir`` should point at a pre-populated Hugging Face hub
    cache (a directory of ``models--org--name/`` folders); when it's given,
    loading is forced local-only -- no network call, matching "load this
    from the directory on disk" precisely."""

    def __init__(
        self,
        repo_id: str,
        cache_dir: Optional[str] = None,
        dtype: str = "bfloat16",
        max_new_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "torch, transformers, and accelerate are required for vllm.type='local_hf'. "
                "Install them with: pip install -U torch transformers accelerate"
            ) from exc

        self._torch = torch
        self._max_new_tokens = max_new_tokens
        local_only = bool(cache_dir)
        torch_dtype = getattr(torch, dtype)

        self._processor = AutoProcessor.from_pretrained(
            repo_id, cache_dir=cache_dir, local_files_only=local_only
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            repo_id,
            cache_dir=cache_dir,
            local_files_only=local_only,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self._model.eval()

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        from PIL import Image

        images = [Image.open(path).convert("RGB") for path in _normalize_image_paths(image_path)]
        prompt_text = render_chat_prompt(self._processor, system_prompt, user_prompt, len(images))
        inputs = self._processor(images=images, text=prompt_text, return_tensors="pt").to(self._model.device)

        # temperature None = "default" in the config: leave sampling to the checkpoint's generation_config (Qwen3-VL
        # samples, temperature 0.7, top-p 0.8, top-k 20), as the hosted backends do; 0 = greedy; > 0 = sample at it.
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": self._max_new_tokens}
        if temperature is not None:
            gen_kwargs["do_sample"] = temperature > 0
            if temperature > 0:
                gen_kwargs["temperature"] = temperature

        with self._torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[:, inputs["input_ids"].shape[-1] :]
        return self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


class HFInferenceAPIClient:
    """``type: hf_inference_api`` -- Hugging Face Inference Providers (hosted)."""

    def __init__(
        self,
        model_id: str,
        token: str,
        provider: str = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for vllm.type='hf_inference_api'. "
                "Install it with: pip install -U huggingface_hub"
            ) from exc

        self._client = InferenceClient(model=model_id, provider=provider, token=token)
        self._max_tokens = max_tokens

    def generate(self, image_path: ImagePathArg, system_prompt, user_prompt, temperature=None) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for path in _normalize_image_paths(image_path):
            content.append({"type": "image_url", "image_url": {"url": _to_data_url(path)}})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        kwargs: Dict[str, Any] = {"max_tokens": self._max_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._client.chat_completion(messages=messages, **kwargs)
        return response.choices[0].message.content


_CLIENT_OVERRIDE: Optional["ModelClient"] = None


def use_client(client: Optional["ModelClient"]) -> None:
    """Make every run use ``client`` instead of building one from the model config (tests, custom backends).
    Pass None to go back to the config."""
    global _CLIENT_OVERRIDE
    _CLIENT_OVERRIDE = client


_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any, model: str = "") -> Any:
    """Replace ${NAME} in string values with the environment variable NAME (recursively through dicts/lists)."""
    if isinstance(value, dict):
        return {k: _expand_env(v, model) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v, model) for v in value]
    if not isinstance(value, str):
        return value

    def sub(m):
        name = m.group(1)
        if name not in os.environ:
            raise ValueError(f"model {model!r} needs the environment variable {name} (see configs/models.json)")
        return os.environ[name]

    return _ENV_REF.sub(sub, value)


def _require(cfg: Dict[str, Any], api_type: str, *keys: str) -> None:
    missing = [k for k in keys if not cfg.get(k)]
    if missing:
        raise ValueError(f"type={api_type!r} needs {', '.join(missing)} in its configs/models.json entry")


def build_model_client(vllm_cfg: Dict[str, Any]) -> ModelClient:
    """Build the client for one configs/models.json entry (keyed by its ``type``)."""
    if _CLIENT_OVERRIDE is not None:
        return _CLIENT_OVERRIDE
    cfg = _expand_env(dict(vllm_cfg), str(vllm_cfg.get("model", "")))
    api_type = cfg.get("type", "openai")
    # "model" is the provider's model id; "deployment" is the older name for it.
    model = cfg.get("model") or cfg.get("deployment")
    cfg["model"] = model
    # Thinking models spend part of this budget on reasoning, so they need more than DEFAULT_MAX_TOKENS.
    max_tokens = int(cfg.get("max_tokens") or DEFAULT_MAX_TOKENS)
    reasoning_effort = _parse_reasoning_effort(cfg.get("reasoning_effort"))

    if api_type in ("openai", "azure_openai"):
        _require(cfg, api_type, "model", "api_key")
        client = OpenAI(base_url=cfg.get("base_url"), api_key=cfg["api_key"])
        return OpenAICompatibleClient(client, model, max_tokens, reasoning_effort, cfg.get("token_param", "max_tokens"))

    if api_type == "azure":
        _require(cfg, api_type, "model", "api_key", "azure_endpoint")
        client = AzureOpenAI(api_version=cfg.get("api_version", "2024-12-01-preview"),
                             azure_endpoint=cfg["azure_endpoint"], api_key=cfg["api_key"])
        return AzureOpenAIClient(client, model, max_tokens, reasoning_effort)

    if api_type in ("anthropic", "anthropic_foundry"):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError('type="anthropic" needs the anthropic package: pip install anthropic') from exc
        _require(cfg, api_type, "model", "api_key")
        if api_type == "anthropic_foundry":
            _require(cfg, api_type, "base_url")
            client = anthropic.AnthropicFoundry(api_key=cfg["api_key"], base_url=cfg["base_url"])
        else:
            client = anthropic.Anthropic(api_key=cfg["api_key"], base_url=cfg.get("base_url"))
        return AnthropicClient(client, model, max_tokens, reasoning_effort)

    if api_type == "google_genai":
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError('type="google_genai" needs the google-genai package: pip install google-genai') from exc
        _require(cfg, api_type, "model", "api_key")
        return GoogleGenAIClient(genai.Client(api_key=cfg["api_key"]), model, max_tokens, reasoning_effort)

    if api_type == "local_hf":
        _require(cfg, api_type, "repo_id")
        return LocalHFClient(cfg["repo_id"], cache_dir=cfg.get("cache_dir"), dtype=cfg.get("dtype", "bfloat16"),
                             max_new_tokens=max_tokens)

    if api_type == "hf_inference_api":
        _require(cfg, api_type, "model", "api_key")
        return HFInferenceAPIClient(model, token=cfg["api_key"], provider=cfg.get("provider", "auto"),
                                    max_tokens=max_tokens)

    raise ValueError(f"unknown model type {api_type!r}; expected one of: openai, azure, anthropic, "
                     "anthropic_foundry, google_genai, local_hf, hf_inference_api")
