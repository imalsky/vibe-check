# vibe-check working agreement

Standing instructions for Claude Code sessions in this repo.

## What this project is

vibe-check runs reliability checks on ML surrogates before they are trusted
inside scientific software. It builds the validation layer, not new
scientific models. Funded by a 2026 URSSI fellowship; docs/proposal/URSSI.pdf
sets the scope and timeline.md is the fellowship schedule.

## Rules

- numpy-only core. Plotting lives behind the viz extra. No check imports a
  framework (torch, onnx, jax); the user wraps the model in a callable and
  the examples hold any framework code.
- A check returns Status.SKIP when its inputs are missing. Every check has a
  test for a case that should PASS and one that should FAIL. The steps for
  adding a check are in CONTRIBUTING.md.
- ruff check . and pytest pass before every commit. Small commits with plain
  messages. No Claude or AI co-author trailer; commits are Isaac's.
- Every number, plot, or report in the repo comes from code run in the
  session that committed it. If it could not be run, say so.
- The repo is public on GitHub but unreleased: no tag, no PyPI package. Do
  not change visibility, publish to PyPI, or tag a release without Isaac's
  sign-off. Do not commit data, weights, or generated artifacts other than
  the example reports. Nothing under code-for-science-and-society-invoice/
  or private/ is committed.
- Ask before a hard-to-reverse API change the contract does not settle.
- Do not edit blog_posts/ or timeline.md; they were submitted to URSSI.

## Writing style

Plain technical English, short sentences. No emojis. No em dashes; use
commas, colons, or separate sentences. Say what a check tests, not what it
aspires to. State a fact once and point to the file that owns it.
