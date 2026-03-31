"""Tool latency simulator for reproducible AgentStack benchmarks.

Real agents spend 40-60% of wall-clock time waiting for external tools.
This module lets the harness reproduce that idle time without real network calls.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ToolProfile:
    name: str
    mean_latency_ms: float
    std_latency_ms: float
    failure_rate: float       # 0.0 – 1.0
    timeout_ms: float = 10_000.0


# Pre-defined realistic profiles
TOOL_PROFILES: dict[str, ToolProfile] = {
    "web_search":       ToolProfile("web_search",      800.0,  300.0, 0.02),
    "database_query":   ToolProfile("database_query",  150.0,   50.0, 0.01),
    "api_call":         ToolProfile("api_call",        500.0,  200.0, 0.05),
    "code_execution":   ToolProfile("code_execution", 2000.0, 1000.0, 0.03),
    "file_read":        ToolProfile("file_read",        50.0,   20.0, 0.005),
    "calculator":       ToolProfile("calculator",       10.0,    5.0, 0.00),
}


class ToolSimulator:
    """Simulates external tool calls with configurable latency profiles."""

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)
        self._profiles: dict[str, ToolProfile] = dict(TOOL_PROFILES)

    # ------------------------------------------------------------------ #
    # Profile management                                                   #
    # ------------------------------------------------------------------ #

    def add_profile(self, profile: ToolProfile) -> None:
        self._profiles[profile.name] = profile

    def list_tools(self) -> list[str]:
        return sorted(self._profiles.keys())

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _sample_latency(self, profile: ToolProfile) -> tuple[float, bool]:
        """Return (latency_ms, timed_out).  Latency is clipped to [1, timeout_ms]."""
        latency = self._rng.gauss(profile.mean_latency_ms, profile.std_latency_ms)
        latency = max(1.0, latency)
        timed_out = latency > profile.timeout_ms
        latency = min(latency, profile.timeout_ms)
        return latency, timed_out

    def _did_fail(self, profile: ToolProfile) -> bool:
        return self._rng.random() < profile.failure_rate

    def _resolve(self, tool_name: str) -> ToolProfile:
        if tool_name not in self._profiles:
            raise ValueError(
                f"Unknown tool '{tool_name}'. Available: {self.list_tools()}"
            )
        return self._profiles[tool_name]

    # ------------------------------------------------------------------ #
    # Public call interface                                                #
    # ------------------------------------------------------------------ #

    def call(self, tool_name: str) -> dict:
        """Simulate a tool call, sleeping for the sampled latency (real wall time)."""
        profile = self._resolve(tool_name)
        latency_ms, timed_out = self._sample_latency(profile)
        failed = self._did_fail(profile)

        time.sleep(latency_ms / 1000.0)

        return {
            "tool": tool_name,
            "latency_ms": round(latency_ms, 2),
            "success": not (failed or timed_out),
            "timed_out": timed_out,
            "error": "timeout" if timed_out else ("tool_error" if failed else None),
        }

    def call_no_wait(self, tool_name: str) -> dict:
        """Return a simulated result instantly — latency is recorded but not slept."""
        profile = self._resolve(tool_name)
        latency_ms, timed_out = self._sample_latency(profile)
        failed = self._did_fail(profile)

        return {
            "tool": tool_name,
            "latency_ms": round(latency_ms, 2),
            "success": not (failed or timed_out),
            "timed_out": timed_out,
            "error": "timeout" if timed_out else ("tool_error" if failed else None),
        }
