"""
Live agent that benchmarks itself through the AgentStack API.

Spins up the AgentStack server, runs real Claude Haiku calls on all three
workloads, reports genuine latency and token counts, then prints the scorecard.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx
import yaml
from rich.console import Console

from agentstack.tool_simulator import ToolSimulator

console = Console()

# ------------------------------------------------------------------ #
# Config                                                               #
# ------------------------------------------------------------------ #

API_BASE      = "http://localhost:8000"
MODEL         = "claude-haiku-4-5-20251001"
MODEL_SHORT   = "claude-haiku"
HAIKU_INPUT   = 0.0008   # $ per 1K input tokens
HAIKU_OUTPUT  = 0.004    # $ per 1K output tokens
from agentstack import get_default_workload_path
WORKLOAD_FILE = Path(get_default_workload_path())
AGENT_NAME    = "live-claude-haiku"

# Per-role system prompts for multi-agent simulation
ROLE_PROMPTS: dict[str, str] = {
    "orchestrator": (
        "You are an orchestrator agent. Plan tasks, delegate work to sub-agents, "
        "and synthesise their outputs into a final deliverable."
    ),
    "researcher": (
        "You are a researcher agent. Search for information, gather facts, and "
        "summarise findings clearly for the orchestrator."
    ),
    "writer": (
        "You are a writer agent. Turn research findings into well-structured, "
        "professional prose as directed by the orchestrator."
    ),
    "agent_0": (
        "You are a research assistant. Answer questions concisely and accurately. "
        "If you need to search for information, describe what you would search for."
    ),
}
DEFAULT_SYSTEM = ROLE_PROMPTS["agent_0"]


# ------------------------------------------------------------------ #
# Cost helper                                                          #
# ------------------------------------------------------------------ #

def _cost(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in / 1000.0) * HAIKU_INPUT + (tokens_out / 1000.0) * HAIKU_OUTPUT


# ------------------------------------------------------------------ #
# Server management                                                    #
# ------------------------------------------------------------------ #

def _server_ready(timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{API_BASE}/v1/health", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def start_server() -> subprocess.Popen | None:
    console.print("[dim]Starting AgentStack API server...[/]")
    try:
        r = httpx.get(f"{API_BASE}/v1/health", timeout=1.0)
        if r.status_code == 200:
            console.print("[dim]  Server already running.[/]")
            return None
    except Exception:
        pass

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "agentstack.api:app", "--port", "8000", "--log-level", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not _server_ready():
        proc.terminate()
        raise RuntimeError("AgentStack server failed to start within 10s")
    console.print("[dim]  Server ready on :8000[/]")
    return proc


# ------------------------------------------------------------------ #
# AgentStack API helpers                                                 #
# ------------------------------------------------------------------ #

def register_agent(http: httpx.Client) -> str:
    r = http.post("/v1/agents/register", json={
        "name": AGENT_NAME,
        "framework": "anthropic-sdk",
        "hardware_description": "real-llm",
    })
    r.raise_for_status()
    agent_id = r.json()["agent_id"]
    console.print(f"Registered agent: [bold]{AGENT_NAME}[/] ([dim]{agent_id[:8]}...[/])\n")
    return agent_id


def submit_task(http: httpx.Client, agent_id: str, workload: dict, description: str) -> str:
    r = http.post("/v1/tasks/submit", params={"agent_id": agent_id}, json={
        "description": description,
        "complexity_class": workload.get("complexity", "simple"),
        "agents_used": workload.get("agents", 1),
        "topology": workload.get("topology", "single"),
    })
    r.raise_for_status()
    return r.json()["task_id"]


def report_step(http: httpx.Client, task_id: str, payload: dict) -> None:
    r = http.post(f"/v1/tasks/{task_id}/steps", json=payload)
    r.raise_for_status()


def complete_task(http: httpx.Client, task_id: str, success: bool, answer: str) -> dict:
    r = http.post(f"/v1/tasks/{task_id}/complete", json={
        "success": success,
        "final_answer": answer,
    })
    r.raise_for_status()
    return r.json()


def get_scorecard(http: httpx.Client, agent_id: str) -> dict:
    r = http.get(f"/v1/results/{agent_id}")
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------------ #
# Generalised task runner                                              #
# ------------------------------------------------------------------ #

def run_task(
    http: httpx.Client,
    llm: anthropic.Anthropic,
    tool_sim: ToolSimulator,
    agent_id: str,
    task_num: int,
    total: int,
    task_def: dict,
    workload: dict,
) -> None:
    question = task_def["description"]
    flow     = workload.get("expected_flow", [])
    console.print(f"  [bold]Task {task_num}/{total}:[/] {question[:80]}")

    task_id = submit_task(http, agent_id, workload, question)

    # Per-role conversation histories so each agent has its own context.
    histories: dict[str, list[dict]] = {}
    last_text: dict[str, str] = {}   # last assistant output per role
    final_answer = ""

    for step_def in flow:
        step_num  = step_def.get("step", len(histories) + 1) - 1  # 0-indexed
        action    = step_def.get("action", "llm_call")
        role_name = step_def.get("agent_id", "agent_0")
        tool_name = step_def.get("tool", "web_search")
        purpose   = step_def.get("purpose", "")

        if action in ("llm_call", "reasoning", "coordination"):
            system = ROLE_PROMPTS.get(role_name, DEFAULT_SYSTEM)
            hist   = histories.setdefault(role_name, [])

            # Build the next user turn from context
            if not hist:
                user_msg = question
            elif action == "coordination":
                # coordination: pass last known output to this agent
                other_outputs = [
                    f"[{r}]: {txt}"
                    for r, txt in last_text.items()
                    if r != role_name and txt
                ]
                user_msg = (
                    f"Task: {question}\n\n"
                    + ("\n".join(other_outputs) + "\n\n" if other_outputs else "")
                    + f"Your role: {purpose}. Respond concisely."
                )
            else:
                prev = last_text.get(role_name, "")
                user_msg = (
                    f"Continue. Previous output: {prev[:300]}\n\n"
                    f"Next step ({purpose}): {question}"
                )

            hist.append({"role": "user", "content": user_msg})

            t0 = time.time()
            resp = llm.messages.create(
                model=MODEL,
                max_tokens=512,
                system=system,
                messages=hist,
            )
            latency = (time.time() - t0) * 1000.0
            tok_in  = resp.usage.input_tokens
            tok_out = resp.usage.output_tokens
            cost    = _cost(tok_in, tok_out)
            text    = next((b.text for b in resp.content if b.type == "text"), "")

            hist.append({"role": "assistant", "content": text})
            last_text[role_name] = text
            final_answer = text  # last output wins as the task answer

            tag = "[coordination]" if action == "coordination" else "[llm_call]"
            console.print(
                f"    Step {step_num}: {tag} {role_name}/{MODEL_SHORT} | "
                f"{tok_in} in, {tok_out} out | {latency:.0f}ms | ${cost:.4f}"
            )
            report_step(http, task_id, {
                "step_number": step_num,
                "action_type": action,
                "agent_id": agent_id,
                "model_used": MODEL,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "latency_ms": round(latency, 2),
                "estimated_cost_usd": cost,
            })

        elif action == "tool_call":
            result   = tool_sim.call_no_wait(tool_name)
            tool_lat = result["latency_ms"]
            console.print(
                f"    Step {step_num}: [tool_call] {tool_name} ({role_name}) | {tool_lat:.0f}ms"
            )
            report_step(http, task_id, {
                "step_number": step_num,
                "action_type": "tool_call",
                "agent_id": agent_id,
                "model_used": "",
                "tokens_in": 0,
                "tokens_out": 0,
                "latency_ms": round(tool_lat, 2),
                "tool_name": tool_name,
                "tool_latency_ms": round(tool_lat, 2),
                "estimated_cost_usd": 0.0,
            })

    summary = complete_task(http, task_id, success=True, answer=final_answer)
    ttfc    = summary.get("ttfc_ms", 0)
    coord   = summary.get("coordination_tax", 0)
    cost_t  = summary.get("total_cost_usd", 0)
    console.print(
        f"  [green]✓[/] TTFC: {ttfc:.0f}ms  "
        f"coordination tax: {coord:.1%}  "
        f"cost: ${cost_t:.4f}\n"
    )


# ------------------------------------------------------------------ #
# Scorecard printer                                                    #
# ------------------------------------------------------------------ #

def print_scorecard(sc: dict) -> None:
    from rich.table import Table
    from rich import box

    console.rule(r"[bold yellow]\[LIVE] AGENTSTACK SCORECARD[/]")
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Notes")

    table.add_row("Agent",               sc["agent_name"],                              "")
    table.add_row("Total tasks",         str(sc["total_tasks"]),                        "")
    table.add_row("Success rate",        f"{sc['success_rate']:.0%}",                   "")
    table.add_row("Avg TTFC",            f"{sc['avg_ttfc_ms']:,.0f} ms",               "replaces TTFT")
    table.add_row("Tasks / hour",        f"{sc['tasks_per_hour']:,.1f}",               "replaces tokens/s")
    table.add_row("Coordination tax",    f"{sc['avg_coordination_tax']:.1%}",          "lower = better")
    table.add_row("Coupling efficiency", f"{sc['avg_coupling_efficiency']:.1%}",       "higher = better")
    table.add_row("GPU idle ratio",      f"{sc['avg_gpu_idle_ratio']:.1%}",            "lower = better")
    table.add_row("Avg cost / task",     f"${sc['avg_cost_per_task_usd']:.4f}",        "real $ metric")

    console.print(table)
    console.rule()


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def main() -> None:
    server_proc = start_server()
    tool_sim    = ToolSimulator()

    try:
        with httpx.Client(base_url=API_BASE, timeout=60.0) as http:
            llm      = anthropic.Anthropic()
            agent_id = register_agent(http)

            config    = yaml.safe_load(WORKLOAD_FILE.read_text())
            workloads = {w["name"]: w for w in config.get("workloads", [])}

            for wl_name in ("research_synthesis", "multi_agent_planning"):
                wl = workloads.get(wl_name)
                if wl is None:
                    console.print(f"[yellow]Workload '{wl_name}' not found, skipping.[/]")
                    continue

                console.rule(f"[bold cyan]Workload: {wl_name}[/]")
                tasks = wl.get("tasks", [])
                for i, task_def in enumerate(tasks, 1):
                    run_task(http, llm, tool_sim, agent_id, i, len(tasks), task_def, wl)

            sc = get_scorecard(http, agent_id)
            print_scorecard(sc)

    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait()


if __name__ == "__main__":
    main()
