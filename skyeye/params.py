"""Loader for the parameter journal ``params.yaml`` (plan section 10).

Each entry is ``{value, status, next}`` where ``status`` is ``assumed`` or
``measured``. Code reads ``value``; the ``status``/``next`` tags are for humans
tracking how much of the sim is still guesswork.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "params.yaml"


@dataclass(frozen=True)
class Param:
    value: Any
    status: str  # "assumed" | "measured"
    next: str | None = None


class Params:
    """Dict-like view over the journal with attribute-style ``value`` access."""

    def __init__(self, raw: dict[str, dict[str, Any]]):
        self._params = {
            k: Param(value=v["value"], status=v.get("status", "assumed"), next=v.get("next"))
            for k, v in raw.items()
        }

    def __getitem__(self, key: str) -> Param:
        return self._params[key]

    def value(self, key: str) -> Any:
        """Just the value — the common case for sim/algorithm code."""
        return self._params[key].value

    def assumed(self) -> list[str]:
        """Keys still on estimates — the work remaining in the sim<->real loop."""
        return [k for k, p in self._params.items() if p.status == "assumed"]

    def __contains__(self, key: str) -> bool:
        return key in self._params

    def __iter__(self):
        return iter(self._params)


def load_params(path: str | Path | None = None) -> Params:
    """Load the journal. Defaults to ``params.yaml`` at the repo root."""
    path = Path(path) if path is not None else _DEFAULT_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Params(raw)
