"""Core metrics engine for AgentStack — task-level metrics replacing token-level proxies."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class StepMetrics:
    """Metrics for one step in an agent's reasoning chain."""

    step_number: int
    action_type: str  # llm_call | tool_call | coordination | reasoning
    agent_id: str

    model_used: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0

    tool_name: Optional[str] = None
    tool_latency_ms: Optional[float] = None

    # Optional hardware telemetry
    gpu_util_percent: Optional[float] = None
    hbm_used_gb: Optional[float] = None
    power_draw_watts: Optional[float] = None
    kv_cache_pages: Optional[int] = None

    estimated_cost_usd: float = 0.0


@dataclass
class TaskMetrics:
    """Aggregated metrics for one complete task."""

    task_id: str
    task_description: str
    complexity_class: str  # simple | moderate | complex

    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    steps: list[StepMetrics] = field(default_factory=list)

    success: bool = False
    final_answer: str = ""
    ground_truth: str = ""

    agents_used: int = 1
    topology: str = "single"  # single | star | chain | graph | peer

    # ------------------------------------------------------------------ #
    # Computed properties                                                  #
    # ------------------------------------------------------------------ #

    @property
    def ttfc_ms(self) -> float:
        """Time To First Completion in milliseconds."""
        if self.end_time is None:
            return 0.0
        delta = (self.end_time - self.start_time).total_seconds()
        return delta * 1000.0

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens_in + s.tokens_out for s in self.steps)

    @property
    def total_llm_tokens(self) -> int:
        return sum(
            s.tokens_in + s.tokens_out
            for s in self.steps
            if s.action_type in ("llm_call", "reasoning")
        )

    @property
    def total_coordination_tokens(self) -> int:
        return sum(
            s.tokens_in + s.tokens_out
            for s in self.steps
            if s.action_type == "coordination"
        )

    @property
    def coordination_tax(self) -> float:
        """Fraction of tokens spent on inter-agent coordination."""
        if self.total_tokens == 0:
            return 0.0
        return self.total_coordination_tokens / self.total_tokens

    @property
    def coupling_efficiency(self) -> float:
        """Ratio of useful (LLM) compute to total compute — excludes coordination overhead."""
        if self.total_tokens == 0:
            return 0.0
        return self.total_llm_tokens / self.total_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(s.estimated_cost_usd for s in self.steps)

    @property
    def cost_per_completed_task(self) -> float:
        """Real business metric: infinity if the task failed."""
        if not self.success:
            return math.inf
        return self.total_cost_usd

    @property
    def gpu_active_time_ms(self) -> float:
        """Sum of LLM call latencies — time the GPU is actually computing."""
        return sum(
            s.latency_ms
            for s in self.steps
            if s.action_type in ("llm_call", "coordination", "reasoning")
        )

    @property
    def tool_wait_time_ms(self) -> float:
        """Sum of tool latencies — time the GPU sits idle waiting for external calls."""
        return sum(s.tool_latency_ms or 0.0 for s in self.steps if s.action_type == "tool_call")

    @property
    def gpu_idle_ratio(self) -> float:
        """Fraction of wall-clock time the GPU is idle waiting for tools."""
        if self.ttfc_ms == 0:
            return 0.0
        return self.tool_wait_time_ms / self.ttfc_ms

    @property
    def steps_per_second(self) -> float:
        if self.ttfc_ms == 0:
            return 0.0
        return len(self.steps) / (self.ttfc_ms / 1000.0)

    @property
    def tokens_per_step(self) -> float:
        if not self.steps:
            return 0.0
        return self.total_tokens / len(self.steps)

    def summary(self) -> dict:
        return {
            "task_id": self.task_id,
            "description": self.task_description,
            "complexity": self.complexity_class,
            "success": self.success,
            "ttfc_ms": round(self.ttfc_ms, 2),
            "total_tokens": self.total_tokens,
            "total_llm_tokens": self.total_llm_tokens,
            "total_coordination_tokens": self.total_coordination_tokens,
            "coordination_tax": round(self.coordination_tax, 4),
            "coupling_efficiency": round(self.coupling_efficiency, 4),
            "gpu_idle_ratio": round(self.gpu_idle_ratio, 4),
            "gpu_active_time_ms": round(self.gpu_active_time_ms, 2),
            "tool_wait_time_ms": round(self.tool_wait_time_ms, 2),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_completed_task": (
                round(self.cost_per_completed_task, 6)
                if self.success
                else "inf"
            ),
            "steps": len(self.steps),
            "steps_per_second": round(self.steps_per_second, 4),
            "tokens_per_step": round(self.tokens_per_step, 2),
            "agents_used": self.agents_used,
            "topology": self.topology,
        }

    def to_json(self) -> str:
        data = self.summary()
        data["steps_detail"] = [
            {
                "step_number": s.step_number,
                "action_type": s.action_type,
                "agent_id": s.agent_id,
                "model_used": s.model_used,
                "tokens_in": s.tokens_in,
                "tokens_out": s.tokens_out,
                "latency_ms": s.latency_ms,
                "tool_name": s.tool_name,
                "tool_latency_ms": s.tool_latency_ms,
                "estimated_cost_usd": s.estimated_cost_usd,
                "gpu_util_percent": s.gpu_util_percent,
                "hbm_used_gb": s.hbm_used_gb,
                "power_draw_watts": s.power_draw_watts,
                "kv_cache_pages": s.kv_cache_pages,
            }
            for s in self.steps
        ]
        return json.dumps(data, indent=2)


@dataclass
class BenchmarkSummary:
    """Aggregated metrics across all tasks in a benchmark run."""

    agent_name: str
    agent_framework: str
    hardware_description: str
    tasks: list[TaskMetrics] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Computed properties                                                  #
    # ------------------------------------------------------------------ #

    @property
    def total_tasks(self) -> int:
        return len(self.tasks)

    @property
    def success_rate(self) -> float:
        if not self.tasks:
            return 0.0
        return sum(1 for t in self.tasks if t.success) / len(self.tasks)

    @property
    def avg_ttfc_ms(self) -> float:
        if not self.tasks:
            return 0.0
        return sum(t.ttfc_ms for t in self.tasks) / len(self.tasks)

    @property
    def avg_coordination_tax(self) -> float:
        if not self.tasks:
            return 0.0
        return sum(t.coordination_tax for t in self.tasks) / len(self.tasks)

    @property
    def avg_coupling_efficiency(self) -> float:
        if not self.tasks:
            return 0.0
        return sum(t.coupling_efficiency for t in self.tasks) / len(self.tasks)

    @property
    def avg_gpu_idle_ratio(self) -> float:
        if not self.tasks:
            return 0.0
        return sum(t.gpu_idle_ratio for t in self.tasks) / len(self.tasks)

    @property
    def avg_cost_per_task(self) -> float:
        """Average cost over successful tasks only."""
        successful = [t for t in self.tasks if t.success]
        if not successful:
            return 0.0
        return sum(t.total_cost_usd for t in successful) / len(successful)

    @property
    def tasks_per_hour(self) -> float:
        """Throughput: replaces tokens/second."""
        total_ttfc_ms = sum(t.ttfc_ms for t in self.tasks)
        if total_ttfc_ms == 0:
            return 0.0
        return (len(self.tasks) / (total_ttfc_ms / 1000.0)) * 3600.0

    def scorecard(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "agent_framework": self.agent_framework,
            "hardware": self.hardware_description,
            "total_tasks": self.total_tasks,
            "success_rate": round(self.success_rate, 4),
            "avg_ttfc_ms": round(self.avg_ttfc_ms, 2),
            "avg_coordination_tax": round(self.avg_coordination_tax, 4),
            "avg_coupling_efficiency": round(self.avg_coupling_efficiency, 4),
            "avg_gpu_idle_ratio": round(self.avg_gpu_idle_ratio, 4),
            "avg_cost_per_task_usd": round(self.avg_cost_per_task, 6),
            "tasks_per_hour": round(self.tasks_per_hour, 2),
        }

    def to_json(self) -> str:
        data = self.scorecard()
        data["task_results"] = [t.summary() for t in self.tasks]
        return json.dumps(data, indent=2)
