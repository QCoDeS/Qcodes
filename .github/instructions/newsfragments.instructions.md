---
applyTo: "docs/changes/newsfragments/**"
---

Files in `docs/changes/newsfragments/` are changelog entries that towncrier collects into
the release notes. Towncrier links each entry to the pull request named by the number in
its file name, so the name must be correct before the pull request is merged.

- Name a newsfragment `NUMBER.TYPE`, or `NUMBER.TYPE.N` when one pull request adds more
  than one fragment of the same type. `NUMBER` is the number of the pull request that adds
  the file.
- `TYPE` must be one of the fragment types configured under `[tool.towncrier]` in
  `pyproject.toml`: `breaking`, `new`, `improved`, `new_driver`, `improved_driver` or
  `underthehood`.
- The pull request number is only known after the pull request is opened, so contributors
  often add a placeholder such as `xxxx.improved` or `0000.new` and rename it later.

When reviewing a pull request that adds or renames a newsfragment:

- Flag any newsfragment whose `NUMBER` is not the number of the pull request under
  review, including placeholders such as `xxxx`, and suggest the correct file name.
- Flag a `TYPE` that is not one of the configured fragment types.
