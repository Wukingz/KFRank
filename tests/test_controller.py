from __future__ import annotations

import pandas as pd

from kfrank import KFRankController


METRICS = ["AUC", "BA", "MCC", "Recall20LOC", "Effort20Recall"]


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    reference_rows = []
    route_rows = []
    for project in ("alpha", "beta", "gamma"):
        for release, trust in (("r1", 0.8), ("r2", 0.95)):
            base = {
                "target": project,
                "release_key": f"{project}/{release}",
                "AUC": 0.70,
                "BA": 0.65,
                "MCC": 0.20,
                "Recall20LOC": 0.40,
                "Effort20Recall": 0.25,
            }
            reference_rows.append(base)
            current = dict(base)
            current.update(
                {
                    "variant": "KFRank-core",
                    "AUC": 0.71,
                    "BA": 0.66,
                    "MCC": 0.21,
                    "Recall20LOC": 0.42,
                    "Effort20Recall": 0.23,
                }
            )
            rows.append(current)
            route_rows.append(
                {
                    "target": project,
                    "release_key": f"{project}/{release}",
                    "project_enabled": project == "gamma",
                    "release_trust": trust,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(reference_rows), pd.DataFrame(route_rows)


def test_source_calibrated_branch_control_is_generic_and_label_free() -> None:
    current, reference, routes = _inputs()
    controller = KFRankController(
        projects=("alpha", "beta", "gamma"),
        quantile_grid=(0.5,),
        source_feasibility_tolerance=-1.0,
    )
    release, project, summary = controller.apply(
        current, reference, routes, core_variant="KFRank-core"
    )

    gamma = release[release["target"] == "gamma"]
    assert set(gamma["file_route"]) == {"CONSERVATIVE_RECOVERY"}
    assert set(gamma["line_route"]) == {
        "CONSERVATIVE_RECOVERY",
        "HIGH_TRUST_EARNBACK",
    }
    assert int(gamma["earned_back"].sum()) == 1
    assert len(project) == 3
    assert summary["directed_task_count"] == 6
    assert summary["target_labels_used_for_routing"] is False
    assert not any("label" in column.lower() for column in routes.columns)
