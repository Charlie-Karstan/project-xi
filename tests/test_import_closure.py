import importlib


def test_research_modules_import():
    for module in (
        "project_xi.registry",
        "project_xi.pipeline",
        "project_xi_core.expert_forecast",
        "project_xi_core.asset_response",
        "project_xi_core.active_allocation",
    ):
        importlib.import_module(module)
