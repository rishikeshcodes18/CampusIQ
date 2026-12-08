---
name: build-module
description: Build exactly one module from docs/MILESTONES.md by its ID (for example M3.4). Use when the user says /build-module, asks to build a module by ID, or asks to build the next module.
---

# Build module

1. Read the module's row in docs/MILESTONES.md: files, needs, check. If the user gave no ID, pick the first `todo` module whose needs are all `done`, and say which one.
2. If any module in "Needs" is not `done`, stop and say which ones.
3. Read the matching design doc in docs/design/. Read no other design docs.
4. State a short plan: files to create or change, and how the check will be tested.
5. Build only this module's files. Follow the karpathy-guidelines skill and the hard rules and code style in CLAUDE.md.
6. Write `tests/test_<module>.py` for the module's check. Run `pytest tests/test_<module>.py -x -q` until it passes. Run `ruff check` and `ruff format` on changed files.
7. Set the module's status to `built` in docs/MILESTONES.md.
8. Stop. Report: files changed, test result, anything the next module must know. Tell the user to run `/review-module <ID>` with Opus. Do not start the next module.

After review fixes are done and the test passes, set the status to `done`.
