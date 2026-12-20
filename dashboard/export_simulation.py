"""Extract a checked, compact six-trait snapshot from an overall_v2 dashboard release."""

import json
import math
from pathlib import Path
import sys

TRAITS = ["qualifying", "race_pace", "tyre_management", "racecraft", "wet_weather", "execution"]


def extract(data):
    model = data["overall_v2"]
    validation = model["validation"]
    event = data["meta"]["data_as_of"]["event_id"]
    if not (
        model["model"] == validation["model_version"] == "overall-multitrait-v2"
        and model["data_as_of"]["event_id"] == validation["data_as_of"] == event
        and model["status"] == "established"
        and model["validated"] is True
        and validation["passed"] is True
        and validation["chronological"]["gate_passed"] is True
        and validation["synthetic_recovery"]["passed"] is True
        and validation["simulator_invariants"]["passed"] is True
        and model["traits"] == TRAITS
    ):
        raise ValueError("Missing, failed or stale six-trait validation")
    ids = {driver["id"] for driver in data["drivers"]}
    out = {k: model[k] for k in ("fit_id", "data_as_of", "recorded_at", "scenario")}
    out["test"] = validation["chronological"]["finishing_order"]["vs_grid_plus_qualifying"]
    for mode in ("standings", "standings_in_team"):
        rows = model[mode]
        if len(rows) != len(ids) or {r["driver_id"] for r in rows} != ids:
            raise ValueError("Duplicate or missing drivers")
        if not math.isclose(sum(r["p_title"] for r in rows), 1, abs_tol=0.002):
            raise ValueError("Invalid title distribution")
        if not math.isclose(sum(r["points_per_race"] for r in rows), 101, abs_tol=0.002):
            raise ValueError("Expected 101 points per race")
        for r in rows:
            if not (0 <= r["p_title"] <= 1 and 0 <= r["points_per_race"] <= 25
                    and 1 <= r["rank_lo"] <= r["rank_hi"] <= len(rows)
                    and set(r["shapley"]) == set(TRAITS)):
                raise ValueError("Invalid simulation row")
        out[mode] = [{k: r[k] for k in ("driver_id", "points_per_race", "p_title",
                                       "rank_lo", "rank_hi", "shapley")}
                     for r in sorted(rows, key=lambda r: -r["points_per_race"])]
    return out


if __name__ == "__main__":
    result = extract(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
    target = Path(__file__).parent / "src" / "simulation.json"
    target.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
