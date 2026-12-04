from __future__ import annotations

import math
import os
import re
import secrets
from pathlib import Path
from typing import Iterable

from fastapi import Header, HTTPException, status

from studio.config import settings

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")


def sanitize_output_name(name: str | None, default_prefix: str = "output") -> str:
    """Validate an export or download basename against path traversal and unsafe characters."""
    if name is None:
        return default_prefix
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Invalid output_name: cannot be empty.")
    if "\x00" in cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or ":" in cleaned:
        raise ValueError(
            "Invalid output_name: path separators, drive letters, and traversal sequences ('..') are not allowed."
        )
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            "Invalid output_name: must start with alphanumeric and contain only letters, digits, '_', '-', or '.'."
        )
    return cleaned


def resolve_safe_data_path(
    user_path: str,
    *,
    allowed_roots: Iterable[Path] | None = None,
    allow_bare_filename: bool = True,
) -> Path:
    """Restrict user-supplied file paths to trusted directories inside settings.data_dir.

    Bare filenames with no directory separators (such as test fixtures 'mock.mp4') can
    be resolved cleanly inside settings.raw_videos_dir/data_dir when allow_bare_filename=True,
    while absolute paths outside allowed_roots (e.g., '/etc/passwd') and any '..' traversal
    are strictly rejected with ValueError.
    """
    if not isinstance(user_path, str) or not user_path.strip():
        raise ValueError("Invalid file path: path must be a non-empty string.")
    raw = user_path.strip()
    if "\x00" in raw or ".." in Path(raw).parts or ".." in raw.replace("\\", "/").split("/"):
        raise ValueError(f"Path traversal rejected: {user_path!r}")

    roots = [Path(r).resolve() for r in (allowed_roots or [settings.data_dir])]

    # Explicit leading Unix/Windows root prefixes (including '/etc/passwd' on Windows)
    is_explicit_root = raw.startswith("/") or raw.startswith("\\") or bool(re.match(r"^[A-Za-z]:", raw))
    has_sep = ("/" in raw) or ("\\" in raw)

    if not is_explicit_root and not has_sep and allow_bare_filename:
        candidate = (settings.data_dir / raw).resolve()
    elif not is_explicit_root:
        candidate = (settings.base_dir / raw).resolve()
    else:
        candidate = Path(raw).resolve()

    for root in roots:
        try:
            if candidate.is_relative_to(root):
                return candidate
        except AttributeError:
            # Python <3.9 fallback
            if str(candidate).startswith(str(root)):
                return candidate

    raise ValueError(
        f"Access denied: path {user_path!r} resolves outside permitted Studio data directory ({roots[0]})."
    )


def validate_keep_intervals(
    keep_intervals: list[tuple[float, float]] | list[list[float]] | None,
    *,
    min_segment_sec: float = 0.05,
) -> list[tuple[float, float]]:
    """Ensure keep intervals are non-empty, finite, non-negative, and strictly increasing (end > start)."""
    if not keep_intervals:
        raise ValueError("keep_intervals must contain at least one valid [start, end] segment.")

    validated: list[tuple[float, float]] = []
    for idx, item in enumerate(keep_intervals):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Invalid interval at index {idx}: expected (start, end) pair.")
        start_f = float(item[0])
        end_f = float(item[1])
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            raise ValueError(f"Invalid interval at index {idx}: timestamps must be finite numbers.")
        if start_f < 0.0:
            raise ValueError(f"Invalid interval at index {idx}: start ({start_f}) cannot be negative.")
        if end_f <= start_f:
            raise ValueError(
                f"Invalid interval at index {idx}: end ({end_f}) must be greater than start ({start_f})."
            )
        if (end_f - start_f) < min_segment_sec:
            raise ValueError(
                f"Invalid interval at index {idx}: duration ({end_f - start_f:.3f}s) is below minimum {min_segment_sec}s."
            )
        validated.append((start_f, end_f))
    return validated


def get_configured_api_key() -> str:
    """Return configured API key from environment or settings (empty string disables auth in local-only mode)."""
    env_val = os.getenv("STUDIO_API_KEY")
    if env_val is not None:
        return env_val.strip()
    return (settings.studio_api_key or "").strip()


def require_api_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce API key authentication whenever STUDIO_API_KEY is configured."""
    expected = get_configured_api_key()
    if not expected:
        return

    token = (x_api_key or "").strip()
    if not token and authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()

    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: valid X-API-Key or Bearer token required when STUDIO_API_KEY is set.",
            headers={"WWW-Authenticate": "Bearer"},
        )
