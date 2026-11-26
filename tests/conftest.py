from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(autouse=True)
def skip_unavailable_research_test(request):
    if request.node.get_closest_marker("research"):
        from project_xi.inputs import missing_inputs

        if missing_inputs():
            pytest.skip("Exact research input bundle is unavailable")


@pytest.fixture(scope="session")
def primary_run(tmp_path_factory):
    from project_xi.inputs import missing_inputs
    from project_xi.pipeline import reproduce_primary
    from project_xi.audit import audit_training_calls

    if missing_inputs():
        pytest.skip("Exact research input bundle is unavailable")
    with audit_training_calls() as records:
        result = reproduce_primary(tmp_path_factory.mktemp("primary-run") / "primary")
    result["training_audit"] = records
    return result
