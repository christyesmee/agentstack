"""
Live agent for self-hosted OpenAI-compatible backends: vLLM, Ollama, llama.cpp, TGI.

Uses httpx directly — no openai package needed.
Works with any server that exposes /v1/chat/completions and /v1/models.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml
from rich.console import Console

from agentstack.tool_simulator import ToolSimulator

console = Console()

API_BASE      = "http://localhost:8000"
from agentstack import get_default_workload_path
WORKLOAD_FILE = Path(get_default_workload_path())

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
# OpenAI-compatible API helpers (pure httpx, no openai package)        #
# ------------------------------------------------------------------ #

def detect_model(base_url: str, api_key: str) -> str:
    """Return the first model listed by /v1/models."""
    url = base_url.rstrip("/") + "/models"
    r = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=10.0)
    r.raise_for_status()
    data = r.json().get("data", [])
    if not data:
        raise RuntimeError(f"No models returned by {url}")
    model_id = data[0]["id"]
    console.print(f"[dim]  Auto-detected model: {model_id}[/]")
    return model_id


def _chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    timeout: float = 120.0,
) -> tuple[str, int, int]:
    """Call /v1/chat/completions. Returns (text, tokens_in, tokens_out)."""
    url = base_url.rstrip("/") + "/chat/completions"
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "max_tokens": max_tokens},
        timeout=timeout,
    )
    r.raise_for_status()
    body    = r.json()
    text    = body["choices"][0]["message"]["content"] or ""
    tok_in  = body["usage"]["prompt_tokens"]
    tok_out = body["usage"]["completion_tokens"]
    return text, tok_in, tok_out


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
# AgentStack API helpers                                               #
# ------------------------------------------------------------------ #

def _register_agent(http: httpx.Client, agent_name: str, provider_label: str) -> str:
    r = http.post("/v1/agents/register", json={
        "name": agent_name,
        "framework": "httpx-openai-compat",
        "hardware_description": provider_label,
    })
    r.raise_for_status()
    agent_id = r.json()["agent_id"]
    console.print(f"Registered agent: [bold]{agent_name}[/] ([dim]{agent_id[:8]}...[/])\n")
    return agent_id


def _submit_task(http: httpx.Client, agent_id: str, workload: dict, description: str) -> str:
    r = http.post("/v1/tasks/submit", params={"agent_id": agent_id}, json={
        "description": description,
        "complexity_class": workload.get("complexity", "simple"),
        "agents_used": workload.get("agents", 1),
        "topology": workload.get("topology", "single"),
    })
    r.raise_for_status()
    return r.json()["task_id"]


def _report_step(http: httpx.Client, task_id: str, payload: dict) -> None:
    http.post(f"/v1/tasks/{task_id}/steps", json=payload).raise_for_status()


def _complete_task(http: httpx.Client, task_id: str, success: bool, answer: str) -> dict:
    r = http.post(f"/v1/tasks/{task_id}/complete", json={
        "success": success,
        "final_answer": answer,
    })
    r.raise_for_status()
    return r.json()


def _get_scorecard(http: httpx.Client, agent_id: str) -> dict:
    r = http.get(f"/v1/results/{agent_id}")
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------------ #
# Task runner                                                          #
# ------------------------------------------------------------------ #

def _run_task(
    http: httpx.Client,
    base_url: str,
    api_key: str,
    tool_sim: ToolSimulator,
    agent_id: str,
    model: str,
    task_num: int,
    total: int,
    task_def: dict,
    workload: dict,
) -> None:
    question = task_def["description"]
    flow     = workload.get("expected_flow", [])
    console.print(f"  [bold]Task {task_num}/{total}:[/] {question[:80]}")

    task_id = _submit_task(http, agent_id, workload, question)

    histories: dict[str, list[dict]] = {}
    last_text: dict[str, str] = {}
    final_answer = ""

    for step_def in flow:
        step_num  = step_def.get("step", len(histories) + 1) - 1
        action    = step_def.get("action", "llm_call")
        role_name = step_def.get("agent_id", "agent_0")
        tool_name = step_def.get("tool", "web_search")
        purpose   = step_def.get("purpose", "")

        if action in ("llm_call", "reasoning", "coordination"):
            system = ROLE_PROMPTS.get(role_name, DEFAULT_SYSTEM)
            hist   = histories.setdefault(role_name, [])

            if not hist:
                user_msg = question
            elif action == "coordination":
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
            messages = [{"role": "system", "content": system}] + hist

            t0 = time.time()
            text, tok_in, tok_out = _chat(base_url, api_key, model, messages)
            latency = (time.time() - t0) * 1000.0

            hist.append({"role": "assistant", "content": text})
            last_text[role_name] = text
            final_answer = text

            tag = "[coordination]" if action == "coordination" else "[llm_call]"
            console.print(
                f"    Step {step_num}: {tag} {role_name}/{model} | "
                f"{tok_in} in, {tok_out} out | {latency:.0f}ms | self-hosted"
            )
            _report_step(http, task_id, {
                "step_number": step_num,
                "action_type": action,
                "agent_id": agent_id,
                "model_used": model,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "latency_ms": round(latency, 2),
                "estimated_cost_usd": 0.0,
            })

        elif action == "tool_call":
            result   = tool_sim.call_no_wait(tool_name)
            tool_lat = result["latency_ms"]
            console.print(
                f"    Step {step_num}: [tool_call] {tool_name} ({role_name}) | {tool_lat:.0f}ms"
            )
            _report_step(http, task_id, {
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

    summary = _complete_task(http, task_id, success=True, answer=final_answer)
    ttfc   = summary.get("ttfc_ms", 0)
    coord  = summary.get("coordination_tax", 0)
    console.print(
        f"  [green]✓[/] TTFC: {ttfc:.0f}ms  "
        f"coordination tax: {coord:.1%}  "
        f"cost: self-hosted\n"
    )


# ------------------------------------------------------------------ #
# Scorecard printer                                                    #
# ------------------------------------------------------------------ #

def print_scorecard(sc: dict) -> None:
    from rich import box
    from rich.table import Table

    console.rule(r"[bold yellow]\[LIVE] AGENTSTACK SCORECARD[/]")
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Notes")

    table.add_row("Agent",               sc["agent_name"],                        "")
    table.add_row("Total tasks",         str(sc["total_tasks"]),                  "")
    table.add_row("Success rate",        f"{sc['success_rate']:.0%}",             "")
    table.add_row("Avg TTFC",            f"{sc['avg_ttfc_ms']:,.0f} ms",          "replaces TTFT")
    table.add_row("Tasks / hour",        f"{sc['tasks_per_hour']:,.1f}",          "replaces tokens/s")
    table.add_row("Coordination tax",    f"{sc['avg_coordination_tax']:.1%}",     "lower = better")
    table.add_row("Coupling efficiency", f"{sc['avg_coupling_efficiency']:.1%}",  "higher = better")
    table.add_row("GPU idle ratio",      f"{sc['avg_gpu_idle_ratio']:.1%}",       "lower = better")
    table.add_row("Avg cost / task",     "$0.0000",                               "self-hosted — no cloud cost")

    console.print(table)
    console.rule()


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def main(
    base_url: str,
    api_key: str,
    model: str | None = None,
    provider_label: str = "self-hosted",
) -> None:
    if model is None:
        model = detect_model(base_url, api_key)

    agent_name  = f"live-{model}"
    server_proc = start_server()
    tool_sim    = ToolSimulator()

    try:
        with httpx.Client(base_url=API_BASE, timeout=60.0) as http:
            agent_id = _register_agent(http, agent_name, provider_label)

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
                    _run_task(
                        http, base_url, api_key, tool_sim,
                        agent_id, model, i, len(tasks), task_def, wl,
                    )

            sc = _get_scorecard(http, agent_id)
            print_scorecard(sc)

    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait()
