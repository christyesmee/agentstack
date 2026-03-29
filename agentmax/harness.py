"""Benchmark runner for AgentMAX.

Loads workload YAML files, simulates agent execution, collects metrics,
and prints a formatted scorecard.
"""

from __future__ import annotations

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml
from rich.console import Console
from rich.table import Table
from rich import box

from agentmax.metrics import BenchmarkSummary, StepMetrics, TaskMetrics
from agentmax.tool_simulator import ToolSimulator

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

    task_id = str(uuid.uuid4())[:8]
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
    accumulated_context = 0  # context grows as agent reasons (like real agents)

    for step_def in workload_def.get("expected_flow", []):
        action = step_def.get("action", "llm_call")
        est_in = step_def.get("est_tokens_in", 500) + accumulated_context
        est_out = step_def.get("est_tokens_out", 200)
        agent_id = step_def.get("agent_id", "agent_0")
        tool_name = step_def.get("tool", None)
        step_num = step_def.get("step", len(task.steps) + 1)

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
            step.latency_ms = latency
            step.estimated_cost_usd = _cost_for_step(model, est_in, est_out)
            simulated_elapsed_ms += latency
            # Context accumulates with each step's output
            accumulated_context += est_out

        elif action == "tool_call" and tool_name:
            result = tool_sim.call_no_wait(tool_name)
            step.tool_name = tool_name
            step.tool_latency_ms = result["latency_ms"]
            step.latency_ms = result["latency_ms"]
            simulated_elapsed_ms += result["latency_ms"]

        task.steps.append(step)

    task.end_time = start_time + timedelta(milliseconds=simulated_elapsed_ms)
    task.success = True
    task.final_answer = f"[simulated answer for: {task.task_description[:60]}]"

    return task


# ------------------------------------------------------------------ #
# Benchmark runner                                                    #
# ------------------------------------------------------------------ #

def run_benchmark(
    workload_path: str,
    model: str = DEFAULT_MODEL,
    agent_name: str = "AgentMAX-Sim",
    hardware: str = "simulated",
    seed: Optional[int] = None,
) -> BenchmarkSummary:
    rng = random.Random(seed)
    tool_sim = ToolSimulator(seed=seed)

    with open(workload_path) as f:
        config = yaml.safe_load(f)

    summary = BenchmarkSummary(
        agent_name=agent_name,
        agent_framework="AgentMAX-Harness",
        hardware_description=hardware,
    )

    for workload in config.get("workloads", []):
        wl_name = workload.get("name", "unnamed")
        console.print(f"\n[bold cyan]Workload:[/] {wl_name}")

        for task_def in workload.get("tasks", []):
            task = run_simulated_task(task_def, workload, model, tool_sim, rng)
            summary.tasks.append(task)
            _print_task_row(task)

    return summary


def _print_task_row(task: TaskMetrics) -> None:
    status = "[green]PASS[/]" if task.success else "[red]FAIL[/]"
    console.print(
        f"  {status} [{task.complexity_class}] {task.task_description[:55]:<55} "
        f"ttfc={task.ttfc_ms:>7.0f}ms  "
        f"tax={task.coordination_tax:.1%}  "
        f"eff={task.coupling_efficiency:.1%}  "
        f"cost=${task.total_cost_usd:.4f}"
    )


def print_scorecard(summary: BenchmarkSummary) -> None:
    sc = summary.scorecard()

    console.print()
    console.rule("[bold yellow]AgentMAX Scorecard[/]")

    info = Table(box=box.SIMPLE, show_header=False)
    info.add_column(style="bold")
    info.add_column()
    info.add_row("Agent", sc["agent_name"])
    info.add_row("Framework", sc["agent_framework"])
    info.add_row("Hardware", sc["hardware"])
    console.print(info)

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Notes")

    table.add_row("Total tasks",         str(sc["total_tasks"]),                           "")
    table.add_row("Success rate",        f"{sc['success_rate']:.1%}",                      "")
    table.add_row("Avg TTFC",            f"{sc['avg_ttfc_ms']:,.0f} ms",                   "replaces TTFT")
    table.add_row("Tasks / hour",        f"{sc['tasks_per_hour']:,.1f}",                   "replaces tokens/s")
    table.add_row("Avg coordination tax",f"{sc['avg_coordination_tax']:.1%}",              "lower is better")
    table.add_row("Avg coupling eff.",   f"{sc['avg_coupling_efficiency']:.1%}",           "higher is better")
    table.add_row("Avg GPU idle ratio",  f"{sc['avg_gpu_idle_ratio']:.1%}",                "lower is better")
    table.add_row("Avg cost / task",     f"${sc['avg_cost_per_task_usd']:.4f}",            "real $ metric")

    console.print(table)
    console.rule()


# ------------------------------------------------------------------ #
# CLI                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AgentMAX benchmark runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--workload",
        default="workloads/default.yaml",
        help="Path to workload YAML file",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODEL_COSTS.keys()),
        help="LLM model to simulate costs/latency for",
    )
    parser.add_argument("--agent-name", default="AgentMAX-Sim", help="Name of the agent under test")
    parser.add_argument("--hardware",   default="simulated",    help="Hardware description string")
    parser.add_argument("--seed",       type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output",     default=None,           help="Save JSON results to this file")
    args = parser.parse_args()

    summary = run_benchmark(
        workload_path=args.workload,
        model=args.model,
        agent_name=args.agent_name,
        hardware=args.hardware,
        seed=args.seed,
    )

    print_scorecard(summary)

    if args.output:
        out = Path(args.output)
        out.write_text(summary.to_json())
        console.print(f"\n[dim]Results saved to {out}[/]")


if __name__ == "__main__":
    main()
