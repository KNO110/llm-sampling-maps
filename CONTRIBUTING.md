# Contributing to LLM Sampling Maps

For a bug report, include a minimal command, the package version, platform and whether the map is strict or fast. Prefer a synthetic reproduction. Keep model transcripts, local paths and checkpoints private. See [security reporting](SECURITY.md) for sensitive issues.

## Development

From a virtual environment with Python 3.10+, CMake, a C++20 compiler and Node.js 24, run the following from the repository root.

~~~sh
npm ci --prefix viewer
npm run build --prefix viewer
python -m pip install -e ".[test,agent]"
python -m pytest -q
python benchmarks/verify_examples.py
~~~

For browser changes, install the matching Chromium build with `npx playwright install chromium` from `viewer`, or set `LSM_BROWSER=chrome` for local Chrome. Generate the public fixtures in a fresh checkout, then run the offline suite.

~~~sh
lsm build examples/demo.toml
lsm build examples/temperatures.toml
lsm export out/demo.lsmap
lsm export demo:ratio-71 --include demo:ratio-42 -o out/collection.html
lsm export demo:power-fast --include demo:power -o out/collections/he76-boundary.html
python tests/stress_map.py out/stress.lsmap
npm test --prefix viewer
~~~

Use `ruff check` and `ruff format` on changed Python files. Use the viewer's Prettier on changed TypeScript. Rebuild the viewer before packaging. The [reproduction guide](docs/reproducibility.md) covers C++ checks and experiment inputs.

## Reviewing changes

- Include a regression test for behavior changes. For numerical changes, compare a small grid with independent scalar evaluation and document any change to the [numerical contract](docs/numerics.md).
- Preserve the distinction between incomplete coverage, ungraded responses and failed checks. Keep CLI JSON compatible with existing scripts.
- For performance claims, report the model, engine, prompt, seed, domain, output limit and timed stages. Keep failed comparisons and slower runs in the record.
- Use only reviewed, redistributable fixtures. Update the example catalog, notices and verification script together when adding a measured map. Public packaging never needs the private study directories.

Describe the user-visible result, commands you ran and anything you could not verify. A screenshot from a public example helps reviewers evaluate changes to the desktop viewer.
