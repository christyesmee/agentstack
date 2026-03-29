"""FastAPI frontend — any agent can connect and report metrics in real-time."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agentmax.metrics import BenchmarkSummary, StepMetrics, TaskMetrics

app = FastAPI(title="AgentMAX", version="0.1.0", description="Open-source benchmark for agentic AI systems")

# ------------------------------------------------------------------ #
# In-memory storage                                                   #
# ------------------------------------------------------------------ #

registered_agents: dict[str, dict] = {}
active_tasks: dict[str, TaskMetrics] = {}
completed_tasks: dict[str, TaskMetrics] = {}   # keyed by task_id


# ------------------------------------------------------------------ #
# Request / response models                                           #
# ------------------------------------------------------------------ #

class AgentRegistration(BaseModel):
    name: str
    framework: str = ""
    hardware_description: str = ""


class TaskSubmission(BaseModel):
    description: str
    complexity_class: str = "simple"  # simple | moderate | complex
    agents_used: int = 1
    topology: str = "single"          # single | star | chain | graph | peer


class StepReport(BaseModel):
    step_number: int
    action_type: str          # llm_call | tool_call | coordination | reasoning
    agent_id: str
    model_used: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    tool_name: Optional[str] = None
    tool_latency_ms: Optional[float] = None
    estimated_cost_usd: float = 0.0
    # Optional hardware telemetry
    gpu_util_percent: Optional[float] = None
    hbm_used_gb: Optional[float] = None
    power_draw_watts: Optional[float] = None
    kv_cache_pages: Optional[int] = None


class TaskCompletion(BaseModel):
    success: bool
    final_answer: str = ""


# ------------------------------------------------------------------ #
# Endpoints                                                           #
# ------------------------------------------------------------------ #

@app.get("/")
def root():
    return {
        "service": "AgentMAX",
        "version": "0.1.0",
        "endpoints": [
            "POST /v1/agents/register",
            "POST /v1/tasks/submit?agent_id={id}",
            "POST /v1/tasks/{task_id}/steps",
            "POST /v1/tasks/{task_id}/complete",
            "GET  /v1/results/{agent_id}",
            "GET  /v1/leaderboard",
            "GET  /v1/health",
        ],
    }


@app.get("/v1/health")
def health():
    return {
        "status": "ok",
        "registered_agents": len(registered_agents),
        "active_tasks": len(active_tasks),
        "completed_tasks": len(completed_tasks),
    }


@app.post("/v1/agents/register")
def register_agent(body: AgentRegistration):
    agent_id = str(uuid.uuid4())
    registered_agents[agent_id] = {
        "agent_id": agent_id,
        "name": body.name,
        "framework": body.framework,
        "hardware_description": body.hardware_description,
        "registered_at": datetime.utcnow().isoformat(),
    }
    return {"agent_id": agent_id, "name": body.name}


@app.post("/v1/tasks/submit")
def submit_task(body: TaskSubmission, agent_id: str):
    if agent_id not in registered_agents:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not registered")

    task_id = str(uuid.uuid4())
    task = TaskMetrics(
        task_id=task_id,
        task_description=body.description,
        complexity_class=body.complexity_class,
        start_time=datetime.utcnow(),
        agents_used=body.agents_used,
        topology=body.topology,
    )
    active_tasks[task_id] = task
    return {"task_id": task_id, "agent_id": agent_id, "started_at": task.start_time.isoformat()}


@app.post("/v1/tasks/{task_id}/steps")
def report_step(task_id: str, body: StepReport):
    if task_id not in active_tasks:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found or already completed")

    step = StepMetrics(
        step_number=body.step_number,
        action_type=body.action_type,
        agent_id=body.agent_id,
        model_used=body.model_used,
        tokens_in=body.tokens_in,
        tokens_out=body.tokens_out,
        latency_ms=body.latency_ms,
        tool_name=body.tool_name,
        tool_latency_ms=body.tool_latency_ms,
        estimated_cost_usd=body.estimated_cost_usd,
        gpu_util_percent=body.gpu_util_percent,
        hbm_used_gb=body.hbm_used_gb,
        power_draw_watts=body.power_draw_watts,
        kv_cache_pages=body.kv_cache_pages,
    )
    active_tasks[task_id].steps.append(step)
    return {"task_id": task_id, "steps_recorded": len(active_tasks[task_id].steps)}


@app.post("/v1/tasks/{task_id}/complete")
def complete_task(task_id: str, body: TaskCompletion):
    if task_id not in active_tasks:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found or already completed")

    task = active_tasks.pop(task_id)
    task.end_time = datetime.utcnow()
    task.success = body.success
    task.final_answer = body.final_answer
    completed_tasks[task_id] = task

    return task.summary()


@app.get("/v1/results/{agent_id}")
def get_results(agent_id: str):
    if agent_id not in registered_agents:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not registered")

    agent_info = registered_agents[agent_id]
    agent_tasks = [t for t in completed_tasks.values() if any(s.agent_id == agent_id for s in t.steps)]

    summary = BenchmarkSummary(
        agent_name=agent_info["name"],
        agent_framework=agent_info["framework"],
        hardware_description=agent_info["hardware_description"],
        tasks=agent_tasks,
    )
    return summary.scorecard()


@app.get("/v1/leaderboard")
def leaderboard():
    """All agents ranked by coupling efficiency (descending)."""
    entries = []
    for agent_id, info in registered_agents.items():
        agent_tasks = [t for t in completed_tasks.values() if any(s.agent_id == agent_id for s in t.steps)]
        if not agent_tasks:
            continue
        summary = BenchmarkSummary(
            agent_name=info["name"],
            agent_framework=info["framework"],
            hardware_description=info["hardware_description"],
            tasks=agent_tasks,
        )
        sc = summary.scorecard()
        sc["agent_id"] = agent_id
        entries.append(sc)

    entries.sort(key=lambda x: x["avg_coupling_efficiency"], reverse=True)
    return {"leaderboard": entries, "ranked_by": "avg_coupling_efficiency"}
