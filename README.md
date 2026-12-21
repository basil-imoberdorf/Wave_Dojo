# Wave Dojo

Build 2D optical setups (lenses, mirrors, prisms, sources) and watch scalar waves travel through them, simulated on the GPU with Taichi.

- Design: [docs/SPEC.md](docs/SPEC.md)
- Work packages and progress: [docs/PLAN.md](docs/PLAN.md)
- Domain terms: [GLOSSARY.md](GLOSSARY.md)
- Decisions: [docs/adr/](docs/adr/)

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (CUDA or Vulkan).

```
uv sync                                   # create .venv and install dependencies
uv run pytest                             # run the tests
uv run ruff check                         # lint
uv run python benchmarks/bench_stencil.py # solver throughput baseline
uv run python benchmarks/bench_precompute.py # Precompute, seek and estimates
```
