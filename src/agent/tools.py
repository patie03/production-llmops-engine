"""Mock operations tools for the internal ops assistant.

Each tool says whether its output is CACHEABLE:
- policies and runbooks are static documents  -> cacheable
- live service status changes every second    -> NOT cacheable (bypass on write)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

POLICIES = {
    "kubernetes access": (
        "Staging Kubernetes access: open a ticket in the #platform-access queue using the "
        "'K8s Staging Access' form, get approval from your team lead, then run "
        "`opsctl login --cluster staging`. Access is granted to the `dev-readonly` role for 90 days."
    ),
    "password reset": (
        "Password reset: go to https://sso.acme.internal/reset, confirm with your MFA device, "
        "and choose a new password of at least 14 characters. Passwords expire every 180 days."
    ),
    "vpn": (
        "VPN: install Acme Connect from Self Service, sign in with SSO, and choose the 'US-West' gateway. "
        "Split tunnelling is disabled for production networks."
    ),
    "on-call": (
        "On-call: primary on-call acknowledges pages within 5 minutes; escalate to the secondary after 15 "
        "minutes. Hand-off happens every Monday at 10:00 Pacific."
    ),
    "database access": (
        "Production database access is read-only by default. Write access needs a change ticket approved "
        "by the DBA team and expires after 8 hours."
    ),
    "expenses": (
        "Cloud spend over $500 per month on a new service needs FinOps approval before launch."
    ),
}

RUNBOOKS = {
    "redis-failover": [
        "Confirm the primary is unhealthy in the Redis dashboard.",
        "Promote the replica with `opsctl redis promote --cluster cache-prod`.",
        "Update the service discovery record and watch error rates for 10 minutes.",
    ],
    "api-5xx-spike": [
        "Check the latest deploy; roll back if the spike started within 15 minutes of it.",
        "Inspect the trace waterfall for the slowest dependency.",
        "Scale the API deployment by +2 replicas if CPU > 80%.",
    ],
}

SERVICES = ["payments-api", "auth-service", "search", "redis-cache", "billing-worker"]


def search_policies(topic: str) -> dict:
    t = topic.lower()
    best = max(POLICIES, key=lambda k: sum(w in t for w in k.split()))
    if not any(w in t for w in best.split()):
        return {"found": False, "topic": topic, "available_topics": list(POLICIES)}
    return {"found": True, "policy": best, "text": POLICIES[best]}


def summarize_runbook(name: str) -> dict:
    key = name.lower().replace(" ", "-")
    match = next((k for k in RUNBOOKS if k in key or key in k), None)
    if not match:
        return {"found": False, "available_runbooks": list(RUNBOOKS)}
    return {"found": True, "runbook": match, "steps": RUNBOOKS[match]}


def get_service_status(service: str) -> dict:
    """Simulated LIVE database lookup: the answer depends on the current minute."""
    svc = service.lower().strip()
    if svc not in SERVICES:
        return {"found": False, "known_services": SERVICES}
    now = datetime.now(timezone.utc)
    seed = int(hashlib.md5(f"{svc}{now:%Y%m%d%H%M}".encode()).hexdigest(), 16)
    time.sleep(0.05)  # pretend DB round trip
    return {
        "found": True,
        "service": svc,
        "status": "degraded" if seed % 7 == 0 else "healthy",
        "p95_latency_ms": 80 + seed % 120,
        "error_rate_pct": round((seed % 50) / 100, 2),
        "checked_at": now.isoformat(timespec="seconds"),
    }


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[..., dict]
    cacheable: bool
    spec: dict


TOOLS: dict[str, Tool] = {
    "search_policies": Tool(
        "search_policies", search_policies, True,
        {"type": "function", "function": {
            "name": "search_policies",
            "description": "Look up an internal IT/engineering policy (access requests, passwords, VPN, on-call, database access, expenses).",
            "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        }},
    ),
    "summarize_runbook": Tool(
        "summarize_runbook", summarize_runbook, True,
        {"type": "function", "function": {
            "name": "summarize_runbook",
            "description": "Get the steps of an operations runbook, e.g. 'redis-failover' or 'api-5xx-spike'.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        }},
    ),
    "get_service_status": Tool(
        "get_service_status", get_service_status, False,
        {"type": "function", "function": {
            "name": "get_service_status",
            "description": "LIVE database lookup of a service's current health, latency and error rate.",
            "parameters": {"type": "object", "properties": {"service": {"type": "string", "enum": SERVICES}},
                           "required": ["service"]},
        }},
    ),
}


def run_tool(name: str, arguments_json: str) -> tuple[dict, bool]:
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name}"}, False
    try:
        args: dict[str, Any] = json.loads(arguments_json or "{}")
        return tool.fn(**args), tool.cacheable
    except Exception as exc:  # a broken tool call must not crash the request
        return {"error": f"{type(exc).__name__}: {exc}"}, False
