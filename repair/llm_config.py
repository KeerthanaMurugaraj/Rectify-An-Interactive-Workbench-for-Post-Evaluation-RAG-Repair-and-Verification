"""Shared runtime configuration, per-session cloud storage, and multi-provider LLM routing for Rectify.

Supports:
  - anthropic          Claude Haiku / Sonnet (ANTHROPIC_API_KEY)
  - openai             GPT-4o-mini / GPT-4o (OPENAI_API_KEY)
  - mistral            Mistral API — Ministral / Mistral Small (MISTRAL_API_KEY)
  - openrouter         OpenRouter — Qwen 3 / Qwen 2.5 / Ministral (OPENROUTER_API_KEY)
  - huggingface        Hugging Face Inference Router (HF_TOKEN)
  - ollama             Local Ollama server — 100% free/private (OLLAMA_HOST / OLLAMA_BASE_URL)
  - openai_compatible  Any OpenAI-compatible server (RECTIFY_BASE_URL, RECTIFY_API_KEY)

Uses `contextvars.ContextVar` so multi-user Streamlit cloud deployments never leak API keys
or selected providers across concurrent browser sessions via global `os.environ`.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import re
import secrets
import tempfile
from typing import Dict, List


# ── Provider Registry ─────────────────────────────────────────────────────────

LLM_PROVIDERS: Dict[str, Dict[str, object]] = {
    "anthropic": {
        "label": "Claude (Anthropic)",
        "api_key_env": "ANTHROPIC_API_KEY",
        "requires_key": True,
        "default_model": "claude-haiku-4-5-20251001",
        "models": [
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-6",
        ],
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "",
        "base_url_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
        "requires_key": True,
        "default_model": "gpt-4o-mini",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
        ],
    },
    "mistral": {
        "label": "Mistral API (Ministral)",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "requires_key": True,
        "default_model": "ministral-8b-latest",
        "models": [
            "ministral-8b-latest",
            "ministral-3b-latest",
            "mistral-small-latest",
        ],
    },
    "openrouter": {
        "label": "OpenRouter (Qwen / Ministral)",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "requires_key": True,
        "default_model": "qwen/qwen3-8b",
        "models": [
            "qwen/qwen3-8b",
            "qwen/qwen-2.5-72b-instruct",
            "mistralai/ministral-8b",
        ],
    },
    "huggingface": {
        "label": "Hugging Face (Qwen / Mistral)",
        "base_url": "https://router.huggingface.co/v1",
        "api_key_env": "HF_TOKEN",
        "requires_key": True,
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen3-8B",
            "mistralai/Mistral-Small-24B-Instruct-2501",
        ],
    },
    "ollama": {
        "label": "Ollama (Local — Free)",
        "base_url": "http://localhost:11434/v1",
        "base_url_env": "OLLAMA_BASE_URL",
        "api_key_env": "OLLAMA_API_KEY",
        "requires_key": False,
        "default_model": "mistral:latest",
        "models": [
            "mistral:latest",
            "qwen3:8b",
            "ministral-3:8b",
            "qwen2.5:7b",
        ],
    },
    "openai_compatible": {
        "label": "Custom OpenAI-Compatible",
        "base_url": "",
        "base_url_env": "RECTIFY_BASE_URL",
        "api_key_env": "RECTIFY_API_KEY",
        "requires_key": False,
        "default_model": "qwen3:8b",
        "models": [],
    },
}

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

_RUNTIME_CONFIG: ContextVar[Dict[str, str] | None] = ContextVar(
    "rectify_runtime_config", default=None
)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by models like Qwen 3."""
    if not text:
        return ""
    return _THINK_TAG_RE.sub("", text).strip()


def set_runtime_config(config: Dict[str, str] | None) -> None:
    """Bind provider/key overrides to the current thread/async context only."""
    _RUNTIME_CONFIG.set(dict(config) if config is not None else None)


def get_runtime_config() -> Dict[str, str]:
    return dict(_RUNTIME_CONFIG.get() or {})


@contextmanager
def use_runtime_config(overrides: Dict[str, str]):
    """Temporarily merge key/provider overrides into the active context only."""
    base = dict(_RUNTIME_CONFIG.get() or {})
    base.update({k: v for k, v in overrides.items() if v is not None})
    token = _RUNTIME_CONFIG.set(base)
    try:
        yield
    finally:
        _RUNTIME_CONFIG.reset(token)


def get_config_value(key: str, default: str = "") -> str:
    """Read from active session ContextVar first, then os.environ."""
    ctx = _RUNTIME_CONFIG.get()
    if ctx is not None and key in ctx:
        return ctx[key]
    return os.getenv(key, default)


def get_active_provider() -> str:
    """Return active LLM provider (defaults to anthropic if ANTHROPIC_API_KEY is set, else openai/ollama)."""
    explicit = get_config_value("RECTIFY_LLM_PROVIDER", "").strip().lower()
    if explicit and explicit in LLM_PROVIDERS:
        return explicit
    # Backward-compatible auto-detection for CLI/env users
    if get_config_value("ANTHROPIC_API_KEY"):
        return "anthropic"
    if get_config_value("OPENAI_API_KEY"):
        return "openai"
    if get_config_value("MISTRAL_API_KEY"):
        return "mistral"
    if get_config_value("OPENROUTER_API_KEY"):
        return "openrouter"
    if get_config_value("HF_TOKEN"):
        return "huggingface"
    return "ollama"


def get_active_model(provider: str | None = None) -> str:
    override = get_config_value("RECTIFY_LLM_MODEL", "").strip()
    if override:
        return override
    p = (provider or get_active_provider()).lower()
    cfg = LLM_PROVIDERS.get(p, LLM_PROVIDERS["ollama"])
    return str(cfg["default_model"])


def has_provider_credentials(provider: str | None = None) -> bool:
    p = (provider or get_active_provider()).lower()
    cfg = LLM_PROVIDERS.get(p)
    if not cfg:
        return False
    if not cfg.get("requires_key", True):
        return True
    return bool(get_config_value(str(cfg["api_key_env"])))


def _resolve_ollama_v1_url() -> str:
    explicit_v1 = get_config_value("OLLAMA_BASE_URL", "").strip()
    if explicit_v1:
        return explicit_v1
    host = get_config_value("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return host if host.endswith("/v1") else f"{host}/v1"


def _resolve_openai_client_kwargs(provider: str) -> tuple[str, str | None]:
    cfg = LLM_PROVIDERS.get(provider, {})
    if provider == "ollama":
        api_key = get_config_value("OLLAMA_API_KEY") or "ollama"
        return api_key, _resolve_ollama_v1_url()

    base_url_env = cfg.get("base_url_env")
    base_url = (
        (get_config_value(str(base_url_env)) if base_url_env else "")
        or str(cfg.get("base_url", ""))
        or None
    )
    key_env = str(cfg.get("api_key_env", "OPENAI_API_KEY"))
    api_key = get_config_value(key_env) or ("" if cfg.get("requires_key", True) else "local")
    return api_key, base_url


def call_text_llm(
    messages: List[dict],
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    provider: str | None = None,
) -> str:
    """Call the configured LLM provider (Anthropic, OpenAI, Mistral, OpenRouter, HF, or Ollama)."""
    active_provider = (provider or get_active_provider()).lower()
    active_model = model or get_active_model(active_provider)

    if active_provider == "anthropic":
        import anthropic

        api_key = get_config_value("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set.")
        system_msg = ""
        user_messages = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                user_messages.append({"role": m["role"], "content": m["content"]})

        client = anthropic.Anthropic(api_key=api_key)
        kwargs: dict = {
            "model": active_model,
            "max_tokens": max_tokens,
            "messages": user_messages,
            "temperature": temperature,
        }
        if system_msg:
            kwargs["system"] = system_msg
        resp = client.messages.create(**kwargs)
        return resp.content[0].text.strip()

    from openai import OpenAI

    api_key, base_url = _resolve_openai_client_kwargs(active_provider)
    cfg = LLM_PROVIDERS.get(active_provider, {})
    if cfg.get("requires_key", True) and not api_key:
        raise ValueError(f"{cfg.get('api_key_env', 'API key')} is not set for provider {active_provider}.")

    client = OpenAI(api_key=api_key, base_url=base_url)
    out = client.chat.completions.create(
        model=active_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = out.choices[0].message.content or ""
    return strip_think_tags(content).strip()


def build_ragvue_runtime_overrides() -> Dict[str, str]:
    """Translate Rectify's active provider config into RAGVue's ContextVar keys."""
    provider = get_active_provider()
    model = get_active_model(provider)
    overrides: Dict[str, str] = {
        "RAGVUE_JUDGE_PROVIDER": provider,
        "RAGVUE_JUDGE_MODEL": model,
    }
    cfg = LLM_PROVIDERS.get(provider, {})
    key_env = str(cfg.get("api_key_env", ""))
    if key_env:
        val = get_config_value(key_env)
        if val:
            overrides[key_env] = val
    if provider == "ollama":
        overrides["OLLAMA_BASE_URL"] = _resolve_ollama_v1_url()
        overrides["OLLAMA_API_KEY"] = get_config_value("OLLAMA_API_KEY") or "ollama"
    elif provider == "openai_compatible":
        base = get_config_value("RECTIFY_BASE_URL")
        if base:
            overrides["RAGVUE_BASE_URL"] = base
        key = get_config_value("RECTIFY_API_KEY")
        if key:
            overrides["RAGVUE_API_KEY"] = key
    return overrides


# ── Per-session cloud storage isolation ───────────────────────────────────────

def is_cloud_environment() -> bool:
    return bool(
        os.getenv("STREAMLIT_SHARING_MODE")
        or os.getenv("SPACE_ID")
        or os.getenv("RENDER")
        or os.getenv("RECTIFY_CLOUD_MODE") == "1"
        or str(Path.cwd()).startswith("/mount/src")
    )


def get_session_storage_dir() -> Path | None:
    """Return a private per-browser-session temp folder on cloud hosts, or None locally."""
    if not is_cloud_environment():
        return None
    try:
        import streamlit as st

        if "rectify_session_uid" not in st.session_state:
            st.session_state["rectify_session_uid"] = secrets.token_hex(16)
        uid = st.session_state["rectify_session_uid"]
    except Exception:
        uid = "default"
    session_dir = Path(tempfile.gettempdir()) / "rectify_sessions" / uid
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def get_provenance_path() -> Path:
    sdir = get_session_storage_dir()
    if sdir is not None:
        return sdir / "repair_provenance.json"
    return Path("repair_provenance.json")


def get_user_eval_dir() -> Path:
    sdir = get_session_storage_dir()
    if sdir is not None:
        d = sdir / "evals"
        d.mkdir(parents=True, exist_ok=True)
        return d
    d = Path("evals")
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_eval_files() -> List[Path]:
    """Return shipped eval_*.json files plus any session-uploaded evals (deduped by name)."""
    by_name: Dict[str, Path] = {}
    shipped = Path("evals")
    if shipped.exists():
        for p in sorted(shipped.glob("eval_*.json")):
            by_name[p.name] = p
    sdir = get_session_storage_dir()
    if sdir is not None:
        user_evals = sdir / "evals"
        if user_evals.exists():
            for p in sorted(user_evals.glob("*.json")):
                by_name[p.name] = p
    return [by_name[k] for k in sorted(by_name)]


def get_user_delta_dir() -> Path:
    sdir = get_session_storage_dir()
    if sdir is not None:
        d = sdir / "deltas"
        d.mkdir(parents=True, exist_ok=True)
        return d
    d = Path("evals/deltas")
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_delta_files() -> List[Path]:
    """Return shipped demo deltas plus any session-private sandbox deltas."""
    by_name: Dict[str, Path] = {}
    shipped = Path("evals/deltas")
    if shipped.exists():
        for p in sorted(shipped.glob("*.json")):
            by_name[p.name] = p
    sdir = get_session_storage_dir()
    if sdir is not None:
        user_deltas = sdir / "deltas"
        if user_deltas.exists():
            for p in sorted(user_deltas.glob("*.json")):
                by_name[p.name] = p
    return [by_name[k] for k in sorted(by_name)]


def is_shipped_delta(path: Path) -> bool:
    """Protect shipped baseline demo deltas from deletion on shared cloud deployments."""
    if not is_cloud_environment():
        return False
    try:
        return path.resolve().parent == Path("evals/deltas").resolve()
    except Exception:
        return False
