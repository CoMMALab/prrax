import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The tests share problem loaders/validators with benchmarks/benchmark_constrained.py.
sys.path.insert(0, str(ROOT / "benchmarks"))

# Optional git submodules. Tests marked with the matching marker run when the submodule is
# checked out and are skipped (with a warning) when it is not.
OPTIONAL_SUBMODULES = {
    "requires_mcvamp": (ROOT / "benchmarks" / "mcvamp" / "experiments" / "assets", "mcvamp"),
    "requires_prrtc": (ROOT / "benchmarks" / "pRRTC" / "src", "pRRTC"),
}


def _missing(marker: str) -> bool:
    path, _ = OPTIONAL_SUBMODULES[marker]
    return not path.is_dir()


def pytest_configure(config: pytest.Config) -> None:
    for marker, (_, name) in OPTIONAL_SUBMODULES.items():
        config.addinivalue_line("markers", f"{marker}: needs the {name} submodule checked out")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, (path, name) in OPTIONAL_SUBMODULES.items():
        if not _missing(marker):
            continue
        affected = [item for item in items if item.get_closest_marker(marker)]
        if not affected:
            continue
        reason = (
            f"{name} submodule not checked out ({path.relative_to(ROOT)} missing); "
            f"run `git submodule update --init benchmarks/{name}` to enable"
        )
        for item in affected:
            item.add_marker(pytest.mark.skip(reason=reason))
        config.issue_config_time_warning(
            pytest.PytestWarning(f"Skipping {len(affected)} test(s): {reason}"), stacklevel=2
        )
