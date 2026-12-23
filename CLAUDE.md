## Working on Wave Dojo

- The design is in `docs/SPEC.md`, the work packages in `docs/PLAN.md` (finished milestones archived in `docs/plan/`), the domain terms in `GLOSSARY.md`, and decisions in `docs/adr/`. Use the glossary's terms in code, tests and comments.
- **One work package per session.** Each work package in `docs/PLAN.md` starts in a fresh session. Read the plan's working rules first, work only on the package you were given, and end with the handoff: tick the status, add *Notes* (what was built, deviations, measured numbers, warnings for the next package), and commit.
- If you find a work package becoming too large or the spec turning out wrong, stop and tell the user before widening the scope.

## Python conventions

- Tooling: `uv sync`, `uv run pytest`, `uv run ruff check`, `uv run ruff format`. Python 3.13 and numba 0.68.1 are pinned on purpose (ADR 0004). Don't upgrade them without asking.
- Naming follows PEP 8 (snake_case functions and variables, PascalCase classes), with descriptive names and no abbreviations beyond universally known ones.
- Every module starts with a docstring stating its purpose, and for scripts the arguments with types and units.
- All physical quantities are stored in SI units. Put the unit in a trailing comment where a value is assigned, e.g. `cell_size = 25e-9  # [m]`.
- **Speed:** profile before optimizing. Where a CPU hot loop is too slow, use Numba (`@njit`, `cache=True`, `prange` for independent per-cell work) and keep a plain NumPy reference implementation for the tests. The model stays pure Python. GPU work stays in the CUDA C kernels of the `CudaSolver` (ADR 0007): never use `numba.cuda` (ADR 0004).
- Tests build a solver only from the fixture `solver_class` (`tests/conftest.py`) and use only what the `Solver` interface promises, so they run on every solver. What concerns the `CudaSolver` alone goes into `tests/test_solver_cuda.py`, with the fixture `cuda_gpu`.

## Agent skills

### Issue tracker

None. This is a solo project and GitHub is only remote storage: never create issues, pull requests or labels. Work is planned as work packages in `docs/PLAN.md`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
