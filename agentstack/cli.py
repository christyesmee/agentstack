"""AgentStack CLI — single entry point for benchmarking agentic AI systems."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

console = Console()

from agentstack import get_default_workload_path

DEFAULT_WORKLOAD = get_default_workload_path()

_NO_BACKEND_MSG = """\
[bold red]No LLM backend found.[/]

[bold]Local model (recommended — fully open source):[/]
  ollama serve && ollama pull qwen2.5:7b
  [bold cyan]AGENTSTACK_BASE_URL=http://localhost:11434/v1 agentstack run --live[/]

[bold]Anthropic Cloud:[/]
  export ANTHROPIC_API_KEY=sk-ant-...
  [bold cyan]agentstack run --live[/]

[bold]Or run without an LLM (simulation mode, no API key needed):[/]
  [bold cyan]agentstack run[/]
"""


# ------------------------------------------------------------------ #
# Banner                                                               #
# ------------------------------------------------------------------ #

def _print_banner() -> None:
    panel = Panel(
        "[bold white]How fast is your GPU at completing an agent's task?[/]\n"
        "[dim]Open-source benchmark for agentic AI workloads[/]",
        title="[bold cyan]AgentStack Light v0.1[/]",
        subtitle="[dim]unitstack.io[/]",
        border_style="cyan",
        padding=(1, 4),
    )
    console.print(panel)
    console.print()


# ------------------------------------------------------------------ #
# CLI group                                                            #
# ------------------------------------------------------------------ #

@click.group()
def cli() -> None:
    """AgentStack — benchmark how fast your GPU completes an agent's task."""
    _print_banner()


# ------------------------------------------------------------------ #
# run                                                                  #
# ------------------------------------------------------------------ #

@cli.command()
@click.option(
    "--live",
    is_flag=True,
    default=False,
    help="Run with a real LLM (set AGENTSTACK_BASE_URL or ANTHROPIC_API_KEY).",
)
@click.option(
    "--workload",
    default=DEFAULT_WORKLOAD,
    show_default=True,
    help="Path to workload YAML file.",
)
@click.option(
    "--model",
    default=None,
    help="Override LLM model name (sim mode: cost/latency table; live mode: model ID).",
)
@click.option(
    "--agent-name",
    default="AgentStack-Sim",
    show_default=True,
    help="Name shown on the scorecard.",
)
@click.option(
    "--hardware",
    default="simulated",
    show_default=True,
    help="Hardware description string (sim mode only).",
)
@click.option(
    "--seed",
    type=int,
    default=None,
    help="Random seed for reproducible sim results.",
)
@click.option(
    "--output",
    default=None,
    help="Save JSON results to this file (sim mode only).",
)
def run(
    live: bool,
    workload: str,
    model: str | None,
    agent_name: str,
    hardware: str,
    seed: int | None,
    output: str | None,
) -> None:
    """Run the benchmark.

    \b
    Simulation (default) — no API key needed, results in seconds:
      agentstack run

    \b
    Live — real LLM calls, real latency:
      AGENTSTACK_BASE_URL=http://localhost:11434/v1 agentstack run --live
      ANTHROPIC_API_KEY=sk-ant-... agentstack run --live
    """
    if live:
        _run_live(model)
    else:
        _run_sim(workload, model, agent_name, hardware, seed, output)


# ------------------------------------------------------------------ #
# Simulation runner                                                    #
# ------------------------------------------------------------------ #

def _run_sim(
    workload: str,
    model: str | None,
    agent_name: str,
    hardware: str,
    seed: int | None,
    output: str | None,
) -> None:
    from agentstack.harness import DEFAULT_MODEL, MODEL_COSTS, print_scorecard, run_benchmark

    chosen_model = model or DEFAULT_MODEL
    if model and model not in MODEL_COSTS:
        console.print(
            f"[yellow]Unknown model '{model}'. "
            f"Valid choices: {', '.join(MODEL_COSTS)}. Using default.[/]"
        )
        chosen_model = DEFAULT_MODEL

    info = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    info.add_column(style="dim")
    info.add_column(style="dim")
    info.add_row("Mode:", "simulation")
    info.add_row("Model:", chosen_model)
    info.add_row("Workload:", workload)
    console.print(info)
    console.print()

    summary = run_benchmark(
        workload_path=workload,
        model=chosen_model,
        agent_name=agent_name,
        hardware=hardware,
        seed=seed,
    )
    print_scorecard(summary)

    if output:
        Path(output).write_text(summary.to_json())
        console.print(f"\n[dim]Results saved to {output}[/]")


# ------------------------------------------------------------------ #
# Live runner — backend detection                                      #
# ------------------------------------------------------------------ #

def _run_live(model_override: str | None) -> None:
    base_url      = os.environ.get("AGENTSTACK_BASE_URL")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

    # Priority: local/self-hosted > Anthropic
    if base_url:
        _live_openai_compat(
            base_url=base_url,
            api_key=os.environ.get("AGENTSTACK_API_KEY", "not-needed"),
            model=model_override,
            provider_label="self-hosted",
            provider_name=base_url,
        )
    elif anthropic_key:
        _live_anthropic(model_override)
    else:
        console.print(_NO_BACKEND_MSG)
        sys.exit(1)


def _live_anthropic(model_override: str | None) -> None:
    console.print("[dim]Mode: live | provider: Anthropic (claude-haiku-4-5-20251001)[/]\n")
    if model_override:
        console.print(
            "[yellow]Note: --model is ignored for Anthropic live mode. "
            "Set AGENTSTACK_BASE_URL to use a custom model.[/]\n"
        )
    try:
        from agentstack.live_agent import main as anthropic_main
    except ImportError:
        console.print(
            "[bold red]Error:[/] anthropic package is not installed.\n"
            "  pip install 'agentstack-bench[live]'"
        )
        sys.exit(1)
    anthropic_main()


def _live_openai_compat(
    base_url: str,
    api_key: str,
    model: str | None,
    provider_label: str,
    provider_name: str,
) -> None:
    console.print(f"[dim]Mode: live | provider: {provider_name}[/]")
    if model:
        console.print(f"[dim]  Model override: {model}[/]")
    console.print()
    from agentstack.openai_live_agent import main as oai_main
    oai_main(base_url=base_url, api_key=api_key, model=model, provider_label=provider_label)


# ------------------------------------------------------------------ #
# serve                                                                #
# ------------------------------------------------------------------ #

@cli.command()
@click.option(
    "--host", default="0.0.0.0", show_default=True, help="Host to bind to."
)
@click.option(
    "--port", default=8000, show_default=True, help="Port to listen on."
)
@click.option(
    "--dashboard",
    is_flag=True,
    default=False,
    help="Open the dashboard in your browser once the server is ready.",
)
@click.option(
    "--reload", is_flag=True, default=False, help="Enable auto-reload (development)."
)
def serve(host: str, port: int, dashboard: bool, reload: bool) -> None:
    """Start the AgentStack API server.

    Exposes REST endpoints so any agent can connect and report metrics in real-time.
    """
    display_host = "localhost" if host in ("0.0.0.0", "::") else host
    base = f"http://{display_host}:{port}"

    # URLs table
    urls = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    urls.add_column(style="bold")
    urls.add_column(style="underline cyan")
    urls.add_row("Dashboard:", f"{base}/dashboard")
    urls.add_row("API docs: ", f"{base}/docs")
    urls.add_row("Health:   ", f"{base}/v1/health")

    # curl snippet
    curl_snippet = Syntax(
        f'curl -X POST {base}/v1/agents/register \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{{\"name\": \"my-agent\", \"framework\": \"langgraph\"}}'",
        "bash",
        theme="monokai",
        background_color="default",
    )

    panel_content = (
        f"[bold green]AgentStack API server running at[/] [bold]{base}[/]\n\n"
        "[bold]Connect your agent:[/]"
    )
    console.print(Panel(panel_content, border_style="green", padding=(1, 2)))
    console.print(curl_snippet)
    console.print()
    console.print(urls)
    console.print()

    try:
        import uvicorn
    except ImportError:
        console.print(
            "[bold red]Error:[/] uvicorn is not installed.\n"
            "  pip install uvicorn"
        )
        sys.exit(1)

    if dashboard:
        import threading
        import time
        import webbrowser

        def _open_browser() -> None:
            time.sleep(1.5)
            webbrowser.open(f"{base}/dashboard")

        threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(
        "agentstack.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def main() -> None:
    cli()


if __name__ == "__main__":
    main()
