"""bitnet_config — Centralized configuration for the BitNet API server.

All tunables (queue depth, request timeout, Pydantic body caps, max_tokens
limits, etc.) live here. Each setting can be overridden via an environment
variable (BITNET_<SETTING>). The config is loaded once at module import
and frozen — consumers should treat BITNET_CONFIG as read-only.

Why a config file?
  The user explicitly asked for no hardcoded magic numbers in the
  server code. Every tuning knob (concurrency caps, body size limits,
  timeouts, defaults) is one place. Override per deployment without
  touching source code.

Usage:
  from bitnet_config import config
  max_tokens_limit = config.limits.max_tokens
  if req_tokens > max_tokens_limit:
      raise OpenAIError(..., code="max_tokens_too_large")

  # Or read env-overridden values directly
  queue_depth = config.server.max_queue_depth
"""
from __future__ import annotations
import os
from dataclasses import dataclass


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ServerLimits:
    """Request-level limits enforced by Pydantic validation."""
    max_tokens: int = 4096                # BITNET_MAX_TOKENS
    max_content_chars: int = 32768        # BITNET_MAX_CONTENT_CHARS
    max_messages: int = 64                # BITNET_MAX_MESSAGES
    temperature_min: float = 0.0          # BITNET_TEMPERATURE_MIN
    temperature_max: float = 2.0          # BITNET_TEMPERATURE_MAX
    top_p_min: float = 0.0                # BITNET_TOP_P_MIN
    top_p_max: float = 1.0                # BITNET_TOP_P_MAX
    top_k_min: int = 1                    # BITNET_TOP_K_MIN
    rep_penalty_min: float = 0.5          # BITNET_REP_PENALTY_MIN
    rep_penalty_max: float = 2.0          # BITNET_REP_PENALTY_MAX


@dataclass(frozen=True)
class ServerConcurrency:
    """Concurrency / queueing / timeouts."""
    max_queue_depth: int = 8              # BITNET_MAX_QUEUE
    request_timeout_s: float = 120.0      # BITNET_REQUEST_TIMEOUT
    subprocess_timeout_s: float = 300.0   # BITNET_SUBPROCESS_TIMEOUT


@dataclass(frozen=True)
class CORSConfig:
    """CORS policy."""
    origins: tuple[str, ...] = ("*",)     # BITNET_CORS_ORIGINS (comma-separated)
    allow_credentials: bool = False       # BITNET_CORS_CREDENTIALS (default off)
    methods: tuple[str, ...] = ("*",)     # BITNET_CORS_METHODS
    headers: tuple[str, ...] = ("*",)     # BITNET_CORS_HEADERS


@dataclass(frozen=True)
class EngineConfig:
    """Inference engine knobs."""
    prompt_length: int = 128              # BITNET_PROMPT_LENGTH
    gen_length: int = 128                 # BITNET_GEN_LENGTH
    # Default OFF because cudaErrorStreamCaptureInvalidated on some
    # PyTorch/driver combos leaves CUDA poisoned, and the recovery
    # sequence (synchronize + empty_cache + reset_pool) doesn't always
    # bring the stream back. Opt-in via BITNET_ENABLE_CUDA_GRAPHS=1.
    # See CUDA_CAPTURE_FIX_REPORT.md.
    enable_cuda_graphs: bool = False      # BITNET_ENABLE_CUDA_GRAPHS

    # cuda_graph_mode selects which capture strategy the engine uses when
    # enable_cuda_graphs=True. Values:
    #   "single"        — one graph per prefill + one graph for decode, with
    #                     a per-replay in-place bool mask refresh (Subagent-1
    #                     verified path; ~50 TPS on RTX 3070 with fp16).
    #   "per_position"  — N separate decode graphs, one per position
    #                     prompt_length..prompt_length+gen_length; no host
    #                     mask-update between replays (this PR's path).
    #                     Higher VRAM cost (one pool of state per position)
    #                     but eliminates the mask-broadcast overhead per step.
    #   "auto"          — pick the strategy that captures fastest on this
    #                     host (default; tries single first, falls back to
    #                     per_position if single fails).
    cuda_graph_mode: str = "auto"         # BITNET_CUDA_GRAPH_MODE

    # Cap on how many per-position decode graphs the engine will allocate.
    # gen_length defaults to 128 and at ~3 MiB per graph state (rough order)
    # we stay well within the RTX 3070's 8 GiB. The cap is here as a safety
    # valve so a caller can't accidentally request 32k decode graphs.
    per_position_graphs_max: int = 512    # BITNET_PER_POSITION_GRAPHS_MAX


@dataclass(frozen=True)
class BitNetConfig:
    """Top-level config; consumers should import this."""
    limits: ServerLimits
    concurrency: ServerConcurrency
    cors: CORSConfig
    engine: EngineConfig
    version: str = "0.3.0"


def _build_config() -> BitNetConfig:
    return BitNetConfig(
        limits=ServerLimits(
            max_tokens=_env_int("BITNET_MAX_TOKENS", 4096),
            max_content_chars=_env_int("BITNET_MAX_CONTENT_CHARS", 32768),
            max_messages=_env_int("BITNET_MAX_MESSAGES", 64),
            temperature_min=_env_float("BITNET_TEMPERATURE_MIN", 0.0),
            temperature_max=_env_float("BITNET_TEMPERATURE_MAX", 2.0),
            top_p_min=_env_float("BITNET_TOP_P_MIN", 0.0),
            top_p_max=_env_float("BITNET_TOP_P_MAX", 1.0),
            top_k_min=_env_int("BITNET_TOP_K_MIN", 1),
            rep_penalty_min=_env_float("BITNET_REP_PENALTY_MIN", 0.5),
            rep_penalty_max=_env_float("BITNET_REP_PENALTY_MAX", 2.0),
        ),
        concurrency=ServerConcurrency(
            max_queue_depth=_env_int("BITNET_MAX_QUEUE", 8),
            request_timeout_s=_env_float("BITNET_REQUEST_TIMEOUT", 120.0),
            subprocess_timeout_s=_env_float("BITNET_SUBPROCESS_TIMEOUT", 300.0),
        ),
        cors=CORSConfig(
            origins=tuple(o.strip() for o in
                          _env_str("BITNET_CORS_ORIGINS", "*").split(",") if o.strip()),
            allow_credentials=_env_bool("BITNET_CORS_CREDENTIALS", False),
            methods=tuple(m.strip() for m in
                          _env_str("BITNET_CORS_METHODS", "*").split(",") if m.strip()),
            headers=tuple(h.strip() for h in
                          _env_str("BITNET_CORS_HEADERS", "*").split(",") if h.strip()),
        ),
        engine=EngineConfig(
            prompt_length=_env_int("BITNET_PROMPT_LENGTH", 128),
            gen_length=_env_int("BITNET_GEN_LENGTH", 128),
            enable_cuda_graphs=_env_bool("BITNET_ENABLE_CUDA_GRAPHS", False),
            cuda_graph_mode=_env_str("BITNET_CUDA_GRAPH_MODE", "auto"),
            per_position_graphs_max=_env_int(
                "BITNET_PER_POSITION_GRAPHS_MAX", 512,
            ),
        ),
    )


# Module-level singleton, built once at import. Tests can `reload()`.
config = _build_config()


def reload() -> BitNetConfig:
    """Re-read environment variables and rebuild config. Useful for tests
    and for hot-reload scenarios."""
    global config
    config = _build_config()
    return config


if __name__ == "__main__":
    # Print current config when invoked directly
    import json
    from dataclasses import asdict
    print(json.dumps({
        "version": config.version,
        "limits": asdict(config.limits),
        "concurrency": asdict(config.concurrency),
        "cors": {
            **asdict(config.cors),
            "origins": list(config.cors.origins),
            "methods": list(config.cors.methods),
            "headers": list(config.cors.headers),
        },
        "engine": asdict(config.engine),
    }, indent=2))
