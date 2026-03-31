"""Benchmark runner for AgentStack.

Loads workload YAML files, simulates agent execution, collects metrics,
and prints a formatted scorecard.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from agentstack.metrics import BenchmarkSummary, StepMetrics, TaskMetrics
from agentstack.tool_simulator import ToolSimulator

console = Console()

# ------------------------------------------------------------------ #
# Model cost table — per 1K tokens                                   #
# ------------------------------------------------------------------ #

MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o":                    {"input": 0.0025,  "output": 0.010},
    "gpt-4o-mini":               {"input": 0.00015, "output": 0.0006},
    "claude-sonnet-4-20250514":  {"input": 0.003,   "output": 0.015},
    "llama-3.1-70b":             {"input": 0.0008,  "output": 0.0008},
}
DEFAULT_MODEL = "claude-sonnet-4-20250514"


# ------------------------------------------------------------------ #
# Latency simulation                                                  #
# ------------------------------------------------------------------ #

def simulate_llm_latency(
    tokens_in: int,
    tokens_out: int,
    rng: random.Random,
) -> float:
    """Return a simulated LLM call latency in milliseconds.

    Components:
      - TTFT:       ~50 ms gaussian (mean=50, std=10)
      - Prefill:    tokens_in / 5000 * 100 ms
      - Generation: tokens_out / 30 * 1000 ms
    """
    ttft = rng.gauss(50.0, 10.0)
    prefill = (tokens_in / 5000.0) * 100.0
    generation = (tokens_out / 30.0) * 1000.0
    return max(1.0, ttft + prefill + generation)


def _cost_for_step(
    model: str,
    tokens_in: int,
    tokens_out: int,
) -> float:
    costs = MODEL_COSTS.get(model, MODEL_COSTS[DEFAULT_MODEL])
    return (tokens_in / 1000.0) * costs["input"] + (tokens_out / 1000.0) * costs["output"]


# ------------------------------------------------------------------ #
# Task simulation                                                     #
# ------------------------------------------------------------------ #

def run_simulated_task(
    task_def: dict,
    workload_def: dict,
    model: str,
    tool_sim: ToolSimulator,
    rng: random.Random,
) -> TaskMetrics:
    """Simulate one task from a workload definition."""

    task_id    = str(uuid.uuid4())[:8]
    start_time = datetime.utcnow()

    task = TaskMetrics(
        task_id=task_id,
        task_description=task_def.get("description", ""),
        complexity_class=workload_def.get("complexity", "simple"),
        start_time=start_time,
        agents_used=workload_def.get("agents", 1),
        topology=workload_def.get("topology", "single"),
        ground_truth=task_def.get("ground_truth", ""),
    )

    simulated_elapsed_ms = 0.0
    accumulated_context  = 0

    for step_def in workload_def.get("expected_flow", []):
        action    = step_def.get("action", "llm_call")
        est_in    = step_def.get("est_tokens_in", 500) + accumulated_context
        est_out   = step_def.get("est_tokens_out", 200)
        agent_id  = step_def.get("agent_id", "agent_0")
        tool_name = step_def.get("tool", None)
        step_num  = step_def.get("step", len(task.steps) + 1)

        step = StepMetrics(
            step_number=step_num,
            action_type=action,
            agent_id=agent_id,
            model_used=model,
            tokens_in=est_in,
            tokens_out=est_out,
        )

        if action in ("llm_call", "reasoning", "coordination"):
            latency = simulate_llm_latency(est_in, est_out, rng)
            step.latency_ms           = latency
            step.estimated_cost_usd   = _cost_for_step(model, est_in, est_out)
            simulated_elapsed_ms     += latency
            accumulated_context      += est_out

        elif action == "tool_call" and tool_name:
            result              = tool_sim.call_no_wait(tool_name)
            step.tool_name      = tool_name
            step.tool_latency_ms = result["latency_ms"]
            step.latency_ms      = result["latency_ms"]
            simulated_elapsed_ms += result["latency_ms"]

        task.steps.append(step)

    task.end_time    = start_time + timedelta(milliseconds=simulated_elapsed_ms)
    task.success     = True
    task.final_answer = f"[simulated answer for: {task.task_description[:60]}]"

    return task


# ------------------------------------------------------------------ #
# Benchmark runner                                                    #
# ------------------------------------------------------------------ #

def run_benchmark(
    workload_path: str,
    model: str = DEFAULT_MODEL,
    agent_name: str = "AgentStack-Sim",
    hardware: str = "simulated",
    seed: Optional[int] = None,
) -> BenchmarkSummary:
    rng      = random.Random(seed)
    tool_sim = ToolSimulator(seed=seed)

    with open(workload_path) as f:
        config = yaml.safe_load(f)

    summary = BenchmarkSummary(
        agent_name=agent_name,
        agent_framework="AgentStack-Harness",
        hardware_description=hardware,
    )

    workloads   = config.get("workloads", [])
    total_tasks = sum(len(w.get("tasks", [])) for w in workloads)

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )

    completed_rows: list[str] = []   # accumulate per-task rows for final display

    with Live(console=console, refresh_per_second=12) as live:
        prog_task = progress.add_task("Running benchmark…", total=total_tasks)

        for workload in workloads:
            wl_name   = workload.get("name", "unnamed")
            wl_tasks  = workload.get("tasks", [])

            for task_def in wl_tasks:
                desc_short = task_def.get("description", "")[:52]
                progress.update(prog_task, description=f"[cyan]{wl_name}[/] › {desc_short}")
                live.update(progress)

                task = run_simulated_task(task_def, workload, model, tool_sim, rng)
                summary.tasks.append(task)

                icon   = "[green]✓[/]" if task.success else "[red]✗[/]"
                row    = (
                    f"  {icon} [dim][{task.complexity_class}][/] "
                    f"{task.task_description[:52]:<52} "
                    f"ttfc=[yellow]{task.ttfc_ms:>7.0f}ms[/]  "
                    f"tax=[{'red' if task.coordination_tax > 0.1 else 'green'}]{task.coordination_tax:.1%}[/]  "
                    f"eff=[{'green' if task.coupling_efficiency > 0.8 else 'yellow'}]{task.coupling_efficiency:.1%}[/]  "
                    f"cost=[cyan]${task.total_cost_usd:.4f}[/]"
                )
                completed_rows.append(row)
                progress.advance(prog_task)
                live.update(progress)

        progress.update(prog_task, description="[green]Done![/]")
        live.update(progress)

    # Print all task rows after the progress bar finishes
    console.print()
    for row in completed_rows:
        console.print(row)

    return summary


# ------------------------------------------------------------------ #
# Scorecard                                                           #
# ------------------------------------------------------------------ #

def print_scorecard(summary: BenchmarkSummary) -> None:
    sc = summary.scorecard()

    # Info sub-table
    info = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    info.add_column(style="bold dim")
    info.add_column()
    info.add_row("Agent",     sc["agent_name"])
    info.add_row("Framework", sc["agent_framework"])
    info.add_row("Hardware",  sc["hardware"])

    # Metrics table
    metrics = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta", padding=(0, 1))
    metrics.add_column("Metric",  style="bold", min_width=22)
    metrics.add_column("Value",   justify="right", min_width=14)
    metrics.add_column("Notes",   style="dim")

    def _rate_color(val: float, good_high: bool) -> str:
        if good_high:
            return "green" if val >= 0.9 else "yellow" if val >= 0.75 else "red"
        return "green" if val <= 0.1 else "yellow" if val <= 0.2 else "red"

    metrics.add_row("Total tasks",          str(sc["total_tasks"]),                          "")
    metrics.add_row("Success rate",         f"{sc['success_rate']:.1%}",                     "")
    metrics.add_row("Avg TTFC",             f"{sc['avg_ttfc_ms']:,.0f} ms",                  "replaces TTFT")
    metrics.add_row("Tasks / hour",         f"{sc['tasks_per_hour']:,.1f}",                  "replaces tokens/s")
    metrics.add_row(
        "Avg coordination tax",
        f"[{_rate_color(sc['avg_coordination_tax'], good_high=False)}]{sc['avg_coordination_tax']:.1%}[/]",
        "lower is better",
    )
    metrics.add_row(
        "Avg coupling eff.",
        f"[{_rate_color(sc['avg_coupling_efficiency'], good_high=True)}]{sc['avg_coupling_efficiency']:.1%}[/]",
        "higher is better",
    )
    metrics.add_row(
        "Avg GPU idle ratio",
        f"[{_rate_color(sc['avg_gpu_idle_ratio'], good_high=False)}]{sc['avg_gpu_idle_ratio']:.1%}[/]",
        "lower is better",
    )
    metrics.add_row("Avg cost / task",      f"${sc['avg_cost_per_task_usd']:.4f}",           "real $ metric")

    panel = Panel(
        metrics,
        title="[bold yellow]AgentStack Scorecard[/]",
        subtitle=f"[dim]{sc['agent_name']} · {sc['hardware']}[/]",
        border_style="yellow",
        padding=(1, 2),
    )
    console.print()
    console.print(info)
    console.print(panel)
