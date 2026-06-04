"""Closed-set model catalog -> wingspan prior for monocular range (branch C).

Pixels can't reveal a target's true size (the scale ambiguity that dominates the
error budget), but the set of aircraft we actually face is *finite*: identify the
model, then read its wingspan from the catalog (``catalog/models.json``). We don't
need absolute size variability — a catalog of the models we expect is enough.

Identification today is keyword matching on a clip's text metadata
(``scripts/infer_params.py``); a visual classifier can replace ``identify`` behind
the same interface later. An unknown target falls back to the size/FOV prior band
(``range_band.py``).

``wingspan_m`` is the max horizontal extent: true wingspan for a fixed-wing, the
motor-to-motor diagonal for a multirotor. ``cls == "manned"`` flags a crewed
aircraft (not a drone — usually out of scope).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[2] / "catalog" / "models.json"


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    cls: str
    wingspan_m: float
    aliases: tuple[str, ...]
    source: str


@lru_cache(maxsize=8)
def load_catalog(path: str | Path = CATALOG_PATH) -> tuple[Model, ...]:
    """Load the model catalog (cached by path)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        Model(
            id=m["id"],
            name=m["name"],
            cls=m.get("class", "?"),
            wingspan_m=float(m["wingspan_m"]),
            aliases=tuple(a.lower() for a in m.get("aliases", ())),
            source=m.get("source", ""),
        )
        for m in data["models"]
    )


def identify(
    text: str, catalog: tuple[Model, ...] | None = None
) -> tuple[Model | None, str | None]:
    """Best catalog match for free text. The longest matching alias wins, so a
    specific model (``"f-4 phantom"``) beats a generic one (``"phantom"``)."""
    catalog = catalog if catalog is not None else load_catalog()
    text = text.lower()
    pairs = sorted(
        ((alias, m) for m in catalog for alias in m.aliases),
        key=lambda p: len(p[0]),
        reverse=True,
    )
    for alias, model in pairs:
        if alias in text:
            return model, alias
    return None, None
