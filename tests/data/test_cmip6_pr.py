from climate_risk.data.cmip6_pr import HISTORICAL_YEARS, SCENARIO_YEARS, VARIABLE, plan_requests


def block(model: str, experiment: str, years) -> dict:
    return {
        "variable": [VARIABLE],
        "temporal_resolution": ["monthly"],
        "model": [model],
        "experiment": [experiment],
        "year": [str(year) for year in years],
    }


def test_a_pair_is_requested_only_if_every_year_needed_is_offered():
    constraints = [
        block("a", "historical", HISTORICAL_YEARS),
        block("a", "ssp2_4_5", SCENARIO_YEARS),
        block("b", "ssp2_4_5", SCENARIO_YEARS[:-1]),
    ]

    plan, missing = plan_requests(constraints, [("a", "historical"), ("a", "ssp2_4_5"), ("b", "ssp2_4_5")])

    assert [(request["model"], request["experiment"]) for request in plan] == [("a", "historical"), ("a", "ssp2_4_5")]
    assert missing == [("b", "ssp2_4_5")]


def test_blocks_of_another_variable_or_resolution_are_ignored():
    other = block("a", "historical", HISTORICAL_YEARS) | {"variable": ["near_surface_air_temperature"]}
    daily = block("a", "historical", HISTORICAL_YEARS) | {"temporal_resolution": ["daily"]}

    plan, missing = plan_requests([other, daily], [("a", "historical")])

    assert plan == []
    assert missing == [("a", "historical")]


def test_years_offered_in_separate_blocks_are_combined():
    halves = [block("a", "historical", HISTORICAL_YEARS[:10]), block("a", "historical", HISTORICAL_YEARS[10:])]

    plan, _ = plan_requests(halves, [("a", "historical")])

    assert plan[0]["year"] == [str(year) for year in HISTORICAL_YEARS]
