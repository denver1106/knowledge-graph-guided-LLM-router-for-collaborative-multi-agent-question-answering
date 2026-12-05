# Project rules

## Git workflow

- Every feature gets its own branch, named `feat/<short-name>` (e.g. `feat/smoke-test`, `feat/clean-rewrite`). Never develop a feature directly on the default branch.
- Branch from the default branch, which holds the baseline commit of the original paper code.
- Commit freely on the feature branch in small steps; the history will be squashed later.
- When a feature is done, merge it into the default branch with a single squash commit (`git merge --squash feat/<name>`), with a message describing the whole feature.
- Only commit or merge when the user asks.
