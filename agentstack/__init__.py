from importlib import resources


def get_default_workload_path() -> str:
    """Return the path to the bundled default workload YAML.

    Uses importlib.resources so this works whether the package is installed
    from PyPI, via `pip install -e .`, or run directly from source.
    """
    return str(resources.files("agentstack").joinpath("workloads/default.yaml"))
