"""Docs must move with the code. These tests fail when a user-visible thing is undocumented."""

import re
from pathlib import Path

from chunkmirage.frontends import FRONTENDS
from chunkmirage.ops.base import list_ops
from chunkmirage.server import create_app

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_every_op_is_in_ops_reference():
    text = (DOCS / "reference" / "ops.md").read_text()
    missing = [name for name in list_ops() if f"`{name}`" not in text]
    assert not missing, f"undocumented ops: {missing} (add rows to docs/reference/ops.md)"


def test_every_op_parameter_has_a_description():
    missing = [
        f"{name}.{param}"
        for name, meta in list_ops().items()
        for param, schema in meta["schema"].get("properties", {}).items()
        if not schema.get("description")
    ]
    assert not missing, f"op parameters without Field(description=...): {missing}"


def test_every_frontend_is_in_formats_page():
    text = (DOCS / "concepts" / "formats.md").read_text()
    missing = [name for name in FRONTENDS if f"`{name}`" not in text]
    assert not missing, f"undocumented frontends: {missing} (update docs/concepts/formats.md)"


def test_every_route_is_in_api_reference():
    text = (DOCS / "reference" / "api.md").read_text()
    app = create_app({})
    # Starlette reports converters like `{path:path}`; docs write plain `{path}`.
    routes = {re.sub(r"\{(\w+):\w+\}", r"{\1}", r.path) for r in app.routes if hasattr(r, "path")}
    # A route without a trailing segment is covered by its documented `{path}` variant.
    missing = [p for p in routes if f"`{p}`" not in text and f"`{p}/{{path}}`" not in text]
    assert not missing, f"undocumented routes: {missing} (update docs/reference/api.md)"


def test_roadmap_does_not_claim_shipped_features_are_future():
    """Cheap guard: anything named here exists, so it must not appear as a roadmap item."""
    text = (DOCS / "roadmap.md").read_text().lower()
    shipped = ["zarr3 frontend", "threshold op", "rest api for live edits"]
    for item in shipped:
        assert not re.search(rf"^\d+\.\s+\*\*.*{re.escape(item)}", text, re.M), f"{item} is shipped"


def test_the_version_is_the_same_everywhere():
    import tomllib

    import chunkmirage

    root = DOCS.parent
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert chunkmirage.__version__ == version
    first = re.search(r"^## (?!Unreleased)(\S+)", (root / "CHANGELOG.md").read_text(), re.M).group(1)
    assert first == version, f"CHANGELOG.md's latest entry is {first}, the package {version}"
    # the browser engine's npm package, in npm's spelling of the version (0.1.0a7 is 0.1.0-alpha.7)
    import json

    npm = json.loads((root / "web" / "engine" / "package.json").read_text())["version"]
    spelling = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", version)
    assert spelling, f"{version} has no npm spelling here: only X.Y.Z with aN, bN or rcN is mapped"
    release, pre, n = spelling.groups()
    spelled = {"a": "alpha", "b": "beta", "rc": "rc"}
    expected = release + (f"-{spelled[pre]}.{n}" if pre else "")
    assert npm == expected, f"web/engine/package.json's version is {npm}, the package {version} ({expected} for npm)"
