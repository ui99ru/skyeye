"""Closed-set model catalog -> wingspan prior (branch C)."""

from skyeye.firing.model_catalog import identify, load_catalog


def test_catalog_loads_with_positive_wingspans():
    catalog = load_catalog()
    assert catalog
    assert all(m.wingspan_m > 0 for m in catalog)
    assert all(m.aliases for m in catalog)  # every model is identifiable


def test_specific_alias_beats_generic():
    # "f-4 phantom" must win over the bare "phantom" (DJI Phantom quad)
    model, alias = identify("Huge RC F-4 Phantom close flyby", load_catalog())
    assert model is not None and model.id == "rc-f4-phantom"
    assert alias == "f-4 phantom"


def test_manned_aircraft_flagged():
    model, _ = identify("YAK 52 Formation Airshow Display Flight", load_catalog())
    assert model is not None and model.cls == "manned"
    assert model.wingspan_m > 5.0  # full-scale, not an RC proxy


def test_unknown_target_returns_none():
    model, alias = identify("random cat compilation video", load_catalog())
    assert model is None and alias is None
