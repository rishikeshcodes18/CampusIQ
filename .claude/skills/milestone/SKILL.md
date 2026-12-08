---
name: milestone
description: Close a project milestone (v0.3, v0.5, v0.7, v0.9, v1.0). Checks the milestone's done-when list, runs tests and eval, records the numbers and tags the commit. Use when the user says a milestone is finished or asks to snapshot or tag it.
---

# Milestone

1. Read docs/MILESTONES.md and find the milestone. Check every "Done when" item. List any that fail and stop. Do not tag a failing milestone.
2. Run `pytest`. Run `python -m eval.run_eval` and save the output to `eval/results/<tag>.json`.
3. Append to docs/CHANGELOG.md: tag, date, modules added, Recall@5, MRR, eval pass count, known limits.
4. `git add -A`, commit with message `milestone <tag>`, then `git tag -a <tag> -m "<one-line summary>"`. Do not push unless the user asks.
5. Change the "Current milestone" line in CLAUDE.md to the next tag.
6. Report to the user: tag, numbers, known limits.
