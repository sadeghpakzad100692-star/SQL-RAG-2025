"""Strict 100% offline environment guard.

Must be invoked at application startup BEFORE importing any ML / HuggingFace /
Sentence-Transformers libraries so zero network requests or telemetry calls
are ever attempted.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse


class OfflinePolicyViolationError(RuntimeError):
    """Raised when an operation attempts to access a non-local internet host."""


def enforce_offline_environment() -> None:
    """Lock environment variables so ML libraries stay strictly offline."""
    offline_vars = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "DIFFUSERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "DO_NOT_TRACK": "1",
        "ANONYMIZED_TELEMETRY": "False",
        "TOKENIZERS_PARALLELISM": "false",
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "no_proxy": "localhost,127.0.0.1,::1",
    }
    for key, value in offline_vars.items():
        os.environ[key] = value


def is_loopback_host(host: str) -> bool:
    """Return True if host refers strictly to loopback (localhost / 127.0.0.0/8 / ::1)."""
    normalized = host.strip().lower().strip("[]")
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(normalized)
        return ip.is_loopback
    except ValueError:
        return False


def is_private_or_local_host(host: str) -> bool:
    """Return True if host is loopback, private RFC1918/ULA IP, or single-label intranet name."""
    normalized = host.strip().lower().strip("[]")
    if not normalized:
        return False
    if is_loopback_host(normalized):
        return True
    try:
        ip = ipaddress.ip_address(normalized)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        if "." not in normalized or normalized.endswith((".local", ".lan", ".internal", ".intranet")):
            return True
        try:
            resolved = socket.gethostbyname(normalized)
            ip = ipaddress.ip_address(resolved)
            return ip.is_loopback or ip.is_private or ip.is_link_local
        except OSError:
            return False


def validate_offline_endpoint(url: str, allow_lan: bool = False) -> str:
    """Validate that an HTTP endpoint targets localhost (or optionally private LAN only)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise OfflinePolicyViolationError(
            f"پروتکل نامعتبر برای سرویس محلی آفلاین: {url!r} (فقط http/https مجاز است)"
        )
    host = parsed.hostname or ""
    if not host:
        raise OfflinePolicyViolationError(f"آدرس میزبان نامعتبر است: {url!r}")

    if allow_lan:
        if not is_private_or_local_host(host):
            raise OfflinePolicyViolationError(
                f"دسترسی به آدرس اینترنتی عمومی مسدود شد ({host}). "
                "برنامه در حالت کاملاً آفلاین است و فقط آدرس‌های محلی یا شبکه داخلی مجاز هستند."
            )
    else:
        if not is_loopback_host(host):
            raise OfflinePolicyViolationError(
                f"دسترسی به آدرس غیرمحلی مسدود شد ({host}). "
                "در حالت «فقط سیستم محلی» فقط localhost / 127.0.0.1 مجاز است "
                "(برای سرور شبکه داخلی آفلاین، گزینه شبکه داخلی را فعال کنید)."
            )

    return url.rstrip("/")
