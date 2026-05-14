from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable

from .matrix import IntegerizedMatrix
from .strategy_api import StrategyContext


StrategyFn = Callable[[StrategyContext], IntegerizedMatrix]


@dataclass(frozen=True)
class LoadedStrategy:
    name: str
    description: str
    path: Path
    apply: StrategyFn


def discover_strategy_names(strategies_dir: Path) -> list[str]:
    if not strategies_dir.exists():
        raise FileNotFoundError(f"strategies directory not found: {strategies_dir}")
    names = [
        path.stem
        for path in strategies_dir.glob("*.py")
        if not path.name.startswith("_")
    ]
    return sorted(names)


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"fp8_strategy_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load strategy module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_strategy(strategies_dir: Path, name: str) -> LoadedStrategy:
    path = strategies_dir / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"strategy not found: {path}")
    module = load_module(path)
    apply = getattr(module, "apply", None)
    if not callable(apply):
        raise TypeError(f"strategy {name} must define callable apply(context)")
    display_name = getattr(module, "NAME", name)
    description = getattr(module, "DESCRIPTION", "")
    return LoadedStrategy(display_name, description, path, apply)


def load_strategies(strategies_dir: Path, names: list[str]) -> list[LoadedStrategy]:
    return [load_strategy(strategies_dir, name) for name in names]
