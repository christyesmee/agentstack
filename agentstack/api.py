"""FastAPI frontend — any agent can connect and report metrics in real-time."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agentstack.metrics import BenchmarkSummary, StepMetrics, TaskMetrics

app = FastAPI(title="AgentStack", version="0.1.0", description="Open-source benchmark for agentic AI systems")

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
        "service": "AgentStack",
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
    result = summary.scorecard()
    result["task_results"] = [t.summary() for t in agent_tasks]
    return result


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


@app.get("/v1/agents")
def list_agents():
    return {"agents": list(registered_agents.values())}


# ------------------------------------------------------------------ #
# Dashboard                                                            #
# ------------------------------------------------------------------ #

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AgentStack Dashboard</title>
<style>
  :root {
    --bg-primary:   #0f1117;
    --bg-secondary: #1a1d27;
    --bg-card:      #1e2130;
    --border:       #2a2d3e;
    --text-primary: #e8eaf0;
    --text-secondary: #8b90a8;
    --text-muted:   #555a72;
    --accent-blue:  #4f8ef7;
    --accent-green: #34d399;
    --accent-amber: #fbbf24;
    --accent-red:   #f87171;
    --accent-purple:#a78bfa;
    --radius:       8px;
    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg-primary); color: var(--text-primary); font-family: var(--font); font-size: 14px; line-height: 1.5; }

  /* ---- layout ---- */
  .page { max-width: 1280px; margin: 0 auto; padding: 0 24px 48px; }
  header { padding: 24px 0 16px; display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
  .logo h1 { font-size: 22px; font-weight: 700; letter-spacing: -0.5px; }
  .logo h1 span { color: var(--accent-blue); }
  .logo p  { color: var(--text-secondary); font-size: 12px; margin-top: 2px; }
  .health-bar { display: flex; gap: 16px; align-items: center; }
  .health-pill { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-secondary); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent-green); box-shadow: 0 0 6px var(--accent-green); }
  .dot.warn { background: var(--accent-amber); box-shadow: 0 0 6px var(--accent-amber); }
  .health-stat { font-weight: 600; color: var(--text-primary); }

  /* ---- GPU config bar ---- */
  .hw-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 20px; padding: 14px 16px; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius); }
  .hw-bar-label { font-size: 11px; text-transform: uppercase; letter-spacing: .8px; color: var(--text-muted); align-self: center; margin-right: 4px; white-space: nowrap; }
  .hw-btn { padding: 5px 12px; border-radius: 20px; border: 1px solid var(--border); background: transparent; color: var(--text-secondary); font-size: 12px; cursor: pointer; transition: all .15s; white-space: nowrap; }
  .hw-btn:hover:not(.planned) { border-color: var(--accent-blue); color: var(--accent-blue); }
  .hw-btn.active { background: var(--accent-blue); border-color: var(--accent-blue); color: #fff; font-weight: 600; }
  .hw-btn.planned { opacity: .4; cursor: default; font-style: italic; }

  /* ---- tabs ---- */
  .tabs { display: flex; gap: 2px; border-bottom: 1px solid var(--border); margin-bottom: 24px; }
  .tab { padding: 10px 18px; cursor: pointer; font-size: 13px; color: var(--text-secondary); border-bottom: 2px solid transparent; transition: all .15s; }
  .tab:hover { color: var(--text-primary); }
  .tab.active { color: var(--accent-blue); border-bottom-color: var(--accent-blue); font-weight: 600; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  /* ---- cards ---- */
  .agent-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 20px; margin-bottom: 20px; }
  .card-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 16px; }
  .card-title { font-size: 16px; font-weight: 700; }
  .card-sub   { font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 700; }
  .badge-green { background: rgba(52,211,153,.15); color: var(--accent-green); }
  .badge-red   { background: rgba(248,113,113,.15); color: var(--accent-red); }
  .badge-amber { background: rgba(251,191,36,.15);  color: var(--accent-amber); }
  .badge-blue  { background: rgba(79,142,247,.15);  color: var(--accent-blue); }
  .badge-purple{ background: rgba(167,139,250,.15); color: var(--accent-purple); }

  /* ---- metric grid ---- */
  .metric-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 20px; }
  @media (max-width: 900px) { .metric-grid { grid-template-columns: repeat(3, 1fr); } }
  .metric-cell { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px; }
  .metric-cell.highlight { border-color: rgba(79,142,247,.4); }
  .metric-label { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: .6px; margin-bottom: 4px; }
  .metric-value { font-size: 22px; font-weight: 700; line-height: 1.2; }
  .metric-value.blue   { color: var(--accent-blue); }
  .metric-value.green  { color: var(--accent-green); }
  .metric-value.amber  { color: var(--accent-amber); }
  .metric-value.red    { color: var(--accent-red); }

  /* ---- progress bars ---- */
  .bars { display: flex; flex-direction: column; gap: 10px; }
  .bar-row { display: flex; align-items: center; gap: 10px; }
  .bar-label { width: 160px; font-size: 12px; color: var(--text-secondary); flex-shrink: 0; }
  .bar-track { flex: 1; height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; }
  .bar-fill  { height: 100%; border-radius: 3px; transition: width .6s ease; }
  .bar-pct   { width: 48px; font-size: 12px; text-align: right; color: var(--text-secondary); }

  /* ---- leaderboard table ---- */
  .lb-table { width: 100%; border-collapse: collapse; }
  .lb-table th { text-align: left; padding: 10px 14px; font-size: 11px; text-transform: uppercase; letter-spacing: .7px; color: var(--text-muted); border-bottom: 1px solid var(--border); white-space: nowrap; }
  .lb-table td { padding: 12px 14px; border-bottom: 1px solid rgba(42,45,62,.6); font-size: 13px; }
  .lb-table tr:last-child td { border-bottom: none; }
  .lb-table tr:hover td { background: rgba(255,255,255,.02); }
  .rank { font-weight: 700; color: var(--text-muted); }
  .rank-1 { color: var(--accent-amber); }
  .rank-2 { color: var(--text-secondary); }
  .rank-3 { color: #c47c3b; }

  /* ---- tasks tab ---- */
  .task-row { display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-bottom: 1px solid rgba(42,45,62,.5); font-size: 12px; }
  .task-row:last-child { border-bottom: none; }
  .task-desc { flex: 1; color: var(--text-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 300px; }
  .task-meta { display: flex; gap: 12px; color: var(--text-muted); white-space: nowrap; }

  /* ---- empty state ---- */
  .empty { padding: 60px 20px; text-align: center; color: var(--text-muted); }
  .empty h3 { font-size: 18px; margin-bottom: 8px; color: var(--text-secondary); }
  .empty code { background: var(--bg-secondary); padding: 2px 8px; border-radius: 4px; font-size: 12px; }

  /* ---- footer pipeline status ---- */
  footer { margin-top: 40px; border-top: 1px solid var(--border); padding-top: 20px; }
  .pipeline { display: flex; gap: 16px; flex-wrap: wrap; }
  .pipeline-block { flex: 1; min-width: 260px; background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 20px; }
  .pipeline-block h4 { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .7px; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
  .pipeline-block p { font-size: 12px; color: var(--text-secondary); }

  /* ---- refresh indicator ---- */
  #refresh-ts { font-size: 11px; color: var(--text-muted); text-align: right; padding-bottom: 6px; }
</style>
</head>
<body>
<div class="page">

  <header>
    <div class="logo">
      <h1>Agent<span>MAX</span></h1>
      <p>Open benchmark for agentic AI systems</p>
    </div>
    <div class="health-bar">
      <div class="health-pill">
        <span class="dot" id="health-dot"></span>
        <span id="health-label">connecting…</span>
      </div>
      <div class="health-pill">Agents: <span class="health-stat" id="h-agents">—</span></div>
      <div class="health-pill">Active tasks: <span class="health-stat" id="h-active">—</span></div>
      <div class="health-pill">Completed: <span class="health-stat" id="h-done">—</span></div>
    </div>
  </header>

  <!-- GPU config bar -->
  <div class="hw-bar">
    <span class="hw-bar-label">Hardware</span>
    <button class="hw-btn active" data-hw="all" onclick="setHw(this,'all')">All</button>
    <button class="hw-btn active" data-hw="real-llm" onclick="setHw(this,'real-llm')">Cloud API</button>
    <button class="hw-btn active" data-hw="simulated" onclick="setHw(this,'simulated')">Simulated</button>
    <button class="hw-btn planned" disabled title="Planned">HPE DL380a 4×H200 — planned</button>
    <button class="hw-btn planned" disabled title="Planned">HPE DL380a 8×H200 — planned</button>
    <button class="hw-btn planned" disabled title="Planned">HPE XD670 8×H100 — planned</button>
    <button class="hw-btn planned" disabled title="Planned">HPE DL380a 4×B200 — planned</button>
  </div>

  <!-- Tabs -->
  <div class="tabs">
    <div class="tab active" onclick="setTab('overview')">Overview</div>
    <div class="tab" onclick="setTab('leaderboard')">Leaderboard</div>
    <div class="tab" onclick="setTab('tasks')">Tasks</div>
  </div>

  <div id="refresh-ts"></div>

  <!-- Overview -->
  <div class="tab-pane active" id="pane-overview">
    <div id="overview-content">
      <div class="empty"><h3>Loading…</h3></div>
    </div>
  </div>

  <!-- Leaderboard -->
  <div class="tab-pane" id="pane-leaderboard">
    <div id="lb-content">
      <div class="empty"><h3>Loading…</h3></div>
    </div>
  </div>

  <!-- Tasks -->
  <div class="tab-pane" id="pane-tasks">
    <div id="tasks-content">
      <div class="empty"><h3>Loading…</h3></div>
    </div>
  </div>

  <!-- Footer -->
  <footer>
    <div class="pipeline">
      <div class="pipeline-block">
        <h4><span class="badge badge-red">Cloud API</span></h4>
        <p>Network round-trip included in all latency measurements. No GPU telemetry available — idle ratio derived from tool wait time vs wall-clock TTFC.</p>
      </div>
      <div class="pipeline-block">
        <h4><span class="badge badge-green">Self-hosted</span></h4>
        <p>Planned: vLLM on HPE hardware with DCGM instrumentation. Pure inference latency + full GPU metrics: utilisation, HBM, power draw, KV-cache pages.</p>
      </div>
    </div>
  </footer>
</div>

<script>
// ------------------------------------------------------------------ //
// State
// ------------------------------------------------------------------ //
let activeHw   = 'all';
let activeTab  = 'overview';
let allAgents  = [];   // raw from /v1/agents
let agentData  = {};   // agent_id -> scorecard from /v1/results/{id}
let lbData     = [];   // from /v1/leaderboard
let taskData   = {};   // agent_id -> [task summaries] reconstructed

// ------------------------------------------------------------------ //
// Tab / HW filter
// ------------------------------------------------------------------ //
function setTab(name) {
  activeTab = name;
  document.querySelectorAll('.tab').forEach((t,i) => {
    const names = ['overview','leaderboard','tasks'];
    t.classList.toggle('active', names[i] === name);
  });
  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === 'pane-' + name);
  });
}

function setHw(btn, hw) {
  activeHw = hw;
  document.querySelectorAll('.hw-btn:not(.planned)').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render();
}

// ------------------------------------------------------------------ //
// Fetch helpers
// ------------------------------------------------------------------ //
async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

function filterAgents(agents) {
  if (activeHw === 'all') return agents;
  return agents.filter(a => (a.hardware_description || '') === activeHw);
}

// ------------------------------------------------------------------ //
// Health poll
// ------------------------------------------------------------------ //
async function pollHealth() {
  try {
    const h = await get('/v1/health');
    document.getElementById('health-dot').className   = 'dot';
    document.getElementById('health-label').textContent = 'online';
    document.getElementById('h-agents').textContent  = h.registered_agents;
    document.getElementById('h-active').textContent  = h.active_tasks;
    document.getElementById('h-done').textContent    = h.completed_tasks;
  } catch {
    document.getElementById('health-dot').className   = 'dot warn';
    document.getElementById('health-label').textContent = 'unreachable';
  }
}

// ------------------------------------------------------------------ //
// Main data refresh
// ------------------------------------------------------------------ //
async function refresh() {
  try {
    // 1. list all agents
    const agentsResp = await get('/v1/agents');
    allAgents = agentsResp.agents || [];

    // 2. results for each agent
    for (const ag of allAgents) {
      try {
        const sc = await get('/v1/results/' + ag.agent_id);
        agentData[ag.agent_id] = { ...ag, ...sc };
      } catch { /* agent has no tasks yet */ }
    }

    // 3. leaderboard
    const lb = await get('/v1/leaderboard');
    lbData = lb.leaderboard || [];

    document.getElementById('refresh-ts').textContent =
      'Last updated: ' + new Date().toLocaleTimeString();

    render();
  } catch (e) {
    console.error('refresh error', e);
  }
}

// ------------------------------------------------------------------ //
// Render helpers
// ------------------------------------------------------------------ //
function fmt(n, decimals=1) { return n == null ? '—' : Number(n).toFixed(decimals); }
function pct(n) { return n == null ? '—' : (Number(n)*100).toFixed(1) + '%'; }
function ms(n)  { return n == null ? '—' : (Number(n)/1000).toFixed(2) + 's'; }
function dollar(n) { return n == null ? '—' : '$' + Number(n).toFixed(4); }

function barHtml(label, value01, colorClass) {
  const w = Math.min(100, Math.max(0, (value01||0)*100)).toFixed(1);
  return `
    <div class="bar-row">
      <span class="bar-label">${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${w}%;background:var(--accent-${colorClass})"></div></div>
      <span class="bar-pct">${w}%</span>
    </div>`;
}

function metricCell(label, value, cls='', highlight=false) {
  return `
    <div class="metric-cell${highlight?' highlight':''}">
      <div class="metric-label">${label}</div>
      <div class="metric-value${cls?' '+cls:''}">${value}</div>
    </div>`;
}

// ------------------------------------------------------------------ //
// Overview
// ------------------------------------------------------------------ //
function renderOverview() {
  const agents = filterAgents(allAgents);
  if (!agents.length) {
    document.getElementById('overview-content').innerHTML = `
      <div class="empty">
        <h3>No agents registered yet.</h3>
        <p>Use <code>POST /v1/agents/register</code> to get started, then run a benchmark.</p>
      </div>`;
    return;
  }

  let html = '';
  for (const ag of agents) {
    const d = agentData[ag.agent_id] || {};
    const hasTasks = d.total_tasks > 0;
    const sr = hasTasks ? pct(d.success_rate) : '—';
    const badgeCls = !hasTasks ? 'badge-amber' : d.success_rate >= 1 ? 'badge-green' : 'badge-red';

    const coordTax  = hasTasks ? d.avg_coordination_tax   : null;
    const coupling  = hasTasks ? d.avg_coupling_efficiency : null;
    const idleRatio = hasTasks ? d.avg_gpu_idle_ratio      : null;

    html += `
    <div class="agent-card">
      <div class="card-header">
        <div>
          <div class="card-title">${ag.name}</div>
          <div class="card-sub">${ag.framework || 'unknown framework'} · ${ag.hardware_description || 'unknown hardware'}</div>
        </div>
        <span class="badge ${badgeCls}">${hasTasks ? 'Success ' + sr : 'No tasks yet'}</span>
      </div>

      <div class="metric-grid">
        ${metricCell('Avg TTFC', hasTasks ? ms(d.avg_ttfc_ms) : '—', 'blue', true)}
        ${metricCell('Cost / task', hasTasks ? dollar(d.avg_cost_per_task_usd) : '—', 'green')}
        ${metricCell('Coordination tax', hasTasks ? pct(coordTax) : '—', coordTax > 0.1 ? 'red' : 'green')}
        ${metricCell('Coupling eff.', hasTasks ? pct(coupling) : '—', coupling > 0.8 ? 'green' : 'amber')}
        ${metricCell('GPU idle ratio', hasTasks ? pct(idleRatio) : '—', 'amber')}
        ${metricCell('Total tasks', hasTasks ? d.total_tasks : '—')}
      </div>

      ${hasTasks ? `
      <div class="bars">
        ${barHtml('Coordination tax', coordTax, 'red')}
        ${barHtml('Coupling efficiency', coupling, 'green')}
        ${barHtml('GPU idle ratio', idleRatio, 'amber')}
      </div>` : ''}
    </div>`;
  }
  document.getElementById('overview-content').innerHTML = html;
}

// ------------------------------------------------------------------ //
// Leaderboard
// ------------------------------------------------------------------ //
function renderLeaderboard() {
  const entries = activeHw === 'all' ? lbData
    : lbData.filter(e => {
        const ag = allAgents.find(a => a.agent_id === e.agent_id);
        return ag && (ag.hardware_description || '') === activeHw;
      });

  if (!entries.length) {
    document.getElementById('lb-content').innerHTML = `
      <div class="empty">
        <h3>No leaderboard data yet.</h3>
        <p>Complete at least one benchmark run to populate the leaderboard.</p>
      </div>`;
    return;
  }

  let rows = '';
  entries.forEach((e, i) => {
    const rank = i + 1;
    const rankCls = rank <= 3 ? `rank-${rank}` : '';
    const taxCls  = e.avg_coordination_tax > 0.1 ? 'badge badge-red' : 'badge badge-green';
    const cplCls  = e.avg_coupling_efficiency > 0.8 ? 'badge badge-green' : 'badge badge-amber';
    rows += `
      <tr>
        <td><span class="rank ${rankCls}">#${rank}</span></td>
        <td><strong>${e.agent_name}</strong><br><span style="color:var(--text-muted);font-size:11px">${e.hardware || ''}</span></td>
        <td>${ms(e.avg_ttfc_ms)}</td>
        <td>${dollar(e.avg_cost_per_task_usd)}</td>
        <td><span class="${taxCls}">${pct(e.avg_coordination_tax)}</span></td>
        <td><span class="${cplCls}">${pct(e.avg_coupling_efficiency)}</span></td>
        <td>${pct(e.success_rate)}</td>
      </tr>`;
  });

  document.getElementById('lb-content').innerHTML = `
    <div style="background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden">
      <table class="lb-table">
        <thead><tr>
          <th>Rank</th><th>Agent</th><th>Avg TTFC</th><th>Cost/task</th>
          <th>Coord. tax</th><th>Coupling eff.</th><th>Success</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

// ------------------------------------------------------------------ //
// Tasks
// ------------------------------------------------------------------ //
function renderTasks() {
  const agents = filterAgents(allAgents);
  if (!agents.length) {
    document.getElementById('tasks-content').innerHTML = `
      <div class="empty"><h3>No tasks yet.</h3></div>`;
    return;
  }

  let html = '';
  for (const ag of agents) {
    const d = agentData[ag.agent_id];
    if (!d || !d.task_results || !d.task_results.length) continue;

    html += `<div class="agent-card">
      <div class="card-header">
        <div class="card-title">${ag.name}</div>
        <span class="badge badge-blue">${d.task_results.length} tasks</span>
      </div>
      <div>`;

    for (const t of d.task_results) {
      const passCls = t.success ? 'badge-green' : 'badge-red';
      const passLbl = t.success ? 'PASS' : 'FAIL';
      html += `
        <div class="task-row">
          <span class="badge ${passCls}">${passLbl}</span>
          <span class="badge badge-purple">${t.complexity}</span>
          <span class="task-desc" title="${t.description}">${t.description}</span>
          <div class="task-meta">
            <span>TTFC ${ms(t.ttfc_ms)}</span>
            <span>${t.steps} steps</span>
            <span>${(t.total_tokens||0).toLocaleString()} tok</span>
            <span>${dollar(t.total_cost_usd)}</span>
            <span>tax ${pct(t.coordination_tax)}</span>
            <span>eff ${pct(t.coupling_efficiency)}</span>
            <span>${t.topology} · ${t.agents_used}a</span>
          </div>
        </div>`;
    }

    html += `</div></div>`;
  }

  if (!html) {
    html = `<div class="empty"><h3>No completed tasks yet.</h3></div>`;
  }
  document.getElementById('tasks-content').innerHTML = html;
}

// ------------------------------------------------------------------ //
// Main render dispatcher
// ------------------------------------------------------------------ //
function render() {
  renderOverview();
  renderLeaderboard();
  renderTasks();
}

// ------------------------------------------------------------------ //
// Bootstrap
// ------------------------------------------------------------------ //
pollHealth();
refresh();
setInterval(pollHealth, 5000);
setInterval(refresh, 10000);
</script>
</body>
</html>"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(content=DASHBOARD_HTML)
