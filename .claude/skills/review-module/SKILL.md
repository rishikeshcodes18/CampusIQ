---
name: review-module
description: Review one built module from docs/MILESTONES.md by its ID (for example M3.4). Checks it against its spec, the hard rules and the code style in CLAUDE.md, and its design doc. Use when the user says /review-module or asks to review a module.
---

# Review module

1. Read the module's row in docs/MILESTONES.md and the matching file in docs/design/.
2. Read only the module's files and its test file.
3. Run `pytest tests/test_<module>.py -x -q` and `ruff check <files>`.
4. Check, in this order:
   - Does the module's check really pass, and does the test test that check?
   - Any hard rule from CLAUDE.md broken?
   - Does it match its design doc? Fixed reply strings exact?
   - Code style from CLAUDE.md: no comments, type hints, Pydantic at boundaries, logging, pathlib, no hard-coded config values.
   - Bugs: edge cases, wrong page numbers, unstable ids, SQL without parameters.
5. Do not edit code. Report findings ranked: must fix, should fix, nit. Each finding: file, line, problem, suggested fix.
6. If there are no must-fix findings, say the module passes review.
