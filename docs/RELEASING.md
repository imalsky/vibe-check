# Releasing

The checklist for a tagged release. Nothing here runs on its own: the tag,
the PyPI publish, and the Zenodo archive each wait for Isaac.

## Once, before the first release

1. On PyPI, add a trusted publisher for the project `vibe-check-ml`: owner
   `imalsky`, repository `vibe-check`, workflow `publish.yml`, environment
   `pypi`. No API token is stored anywhere.
2. In the GitHub repository settings, create the `pypi` environment.
3. On Zenodo, enable the `imalsky/vibe-check` repository under GitHub
   integration. Zenodo archives each GitHub release and mints a DOI; it
   reads `CITATION.cff` for the metadata.

The distribution is `vibe-check-ml`. PyPI refuses `vibe-check`: it drops
`-`, `_`, and `.` when it compares names, so `vibe-check` collides with the
existing project `vibecheck` (KordingLab, a notebook feedback widget, last
released in 2024). That project installs a top-level `vibecheck` package as
well, so the two cannot share an
environment: whichever is installed last overwrites the other's files. The
import name is kept knowingly.

## Each release

1. Run the checks and the examples on a clean tree:

   ```
   ruff check . && pytest
   python examples/quickstart.py
   python examples/robertson/run.py
   python examples/lorenz/run.py
   python examples/fno_burgers/run.py
   python examples/darcy_2d/run.py
   ```

   Commit the regenerated reports. Diffs confined to `speed.inference` and
   the date line are noise; any other diff needs an explanation in the
   commit.
2. Set the version in `pyproject.toml`, `src/vibecheck/__init__.py`, and
   `CITATION.cff` (also `date-released` there), and date the entry in
   `CHANGELOG.md`.
3. Build and try the wheel in a fresh environment:

   ```
   python -m build && twine check dist/*
   python -m venv /tmp/vc && /tmp/vc/bin/pip install dist/*.whl matplotlib
   /tmp/vc/bin/python examples/quickstart.py
   ```
4. Commit, tag, and push the tag:

   ```
   git tag -a v0.1.0 -m "vibe-check 0.1.0"
   git push origin main v0.1.0
   ```

   The `publish` workflow runs the tests, checks that the tag is `v` plus
   the package version, builds, and uploads to PyPI.
5. Create the GitHub release from the tag. Attach `report.html` and
   `report.json` from every example directory, as the proposal promises.
6. Zenodo mints the DOI from the release. Put it in `CITATION.cff`
   (`doi:`) and in the README's citation line.
7. Switch the README install section to `pip install vibe-check-ml`.
