# chunkmirage: notes for AI-assisted sessions

Library + CLI that spoofs zarr v2/v3, N5 and Neuroglancer precomputed over HTTP with a
pipeline of block ops, per-stage caching, and a REST API. General-purpose: not built for
any one downstream project. example-virtual-n5 and cellmap-flow are prior art / example
consumers, not the purpose. Architecture and rationale: `docs/design.md`.

## Workflow

- Env: `uv sync --extra all --extra gpu --group dev --group docs` (`--extra cpu` on a machine
  without an NVIDIA GPU; the two conflict, so not `--all-extras`). In the Claude Code sandbox the
  default uv cache is read-only; use `UV_CACHE_DIR=$PWD/.uv-cache` (gitignored).
- Check: `uv run pytest -q && uv run ruff check src tests examples web && uv run mkdocs build --strict`.
- Browser code (`web/`, TypeScript + Vite, two npm workspaces): the engine `web/engine`
  (`chunkmirage`) and the viewer `web/viewer` (`chunkcast`), which imports the engine only
  by its package name (`web/viewer/test/boundary.test.ts`). `cd web && npm ci && npm run check`; the engine in headless Chromium (Playwright, network
  needed): `npx playwright install chromium-headless-shell` once, then `npm run e2e -w chunkmirage`. After
  changing a Pydantic model it mirrors, regenerate its types:
  `uv run chunkmirage schema --out web/engine/src/generated/chunkmirage.schema.json && (cd web && npm run gen)`.
- Do not push or create the GitHub repo unless asked.

## Documentation policy (non-negotiable)

Docs are part of every change. When you add, remove or rename anything user-visible,
update the matching page in the same commit:

- op → `docs/reference/ops.md`; frontend/URL → `docs/concepts/formats.md`;
  REST route → `docs/reference/api.md`; CLI flag → `docs/reference/cli.md`;
  caching behaviour → `docs/concepts/caching.md`; control page / viewer / events →
  `docs/concepts/interactivity.md`; design decision → `docs/design.md`;
  shipped roadmap item → remove from `docs/roadmap.md` and document where it landed.
- `tests/test_docs.py` enforces ops/frontends/routes coverage; `mkdocs build --strict`
  catches broken links. Keep both green.
- Prefer updating an existing page over adding a new one. Keep `README.md` short and
  pointing at the docs.

## Conventions

- Arrays are numpy C order `(z, y, x)`; N5 and precomputed reverse axis lists at the edge.
- Every pipeline stage is a `ChunkedSource`; caching and halos live there, not in ops.
- The core composes, it doesn't compute: anything with an algorithm in it (every op but
  `downsample` and `python`, computed sources, solvers) goes in `src/chunkmirage_contrib/`,
  wired to the core through entry points only; `tests/test_core_boundary.py` enforces it.
- Ops are pydantic models with class-level `name`, `halo`, `overlap`, `cache` (and `packages` they import
  beyond numpy, for the browser engine); register via
  `@register` and the `chunkmirage.ops` entry point.
