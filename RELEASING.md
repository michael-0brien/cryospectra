# Releasing

Releases are made from the command line with the [GitHub CLI](https://cli.github.com/). Publishing
a release, or a pre-release, builds the package and uploads it to PyPI
(`.github/workflows/publish.yml`), and builds the documentation (`.github/workflows/docs.yml`),
which a release, not a pre-release, also deploys. The version is read from the release's tag, so
there is nothing to edit in the code.

## Pull requests

A release's notes list the titles of the pull requests merged since the last release, grouped by
label (`.github/release.yml`), so write each title as a changelog entry ("Add the Fisher
normalization to `MultipoleBispectrum`") and give it one label:

| Label | Section |
| --- | --- |
| `breaking` | Breaking changes |
| `feature` | New features |
| `bug` | Bug fixes |
| `performance` | Performance |
| `documentation` | Documentation |
| `maintenance`, `dependencies` | Maintenance |
| `skip-changelog` | left out of the notes |

## Publishing

Versions follow [PEP 440](https://peps.python.org/pep-0440/): `0.3.0a1`, `0.3.0b1` and `0.3.0rc1`
are pre-releases, which `pip install cryospectra` skips unless `--pre` is given.

1. Check that CI passes on `main`, tests and documentation build alike.
2. Publish a pre-release, without notes:

   ```bash
   gh release create v0.3.0rc1 --prerelease --notes ""
   ```

3. Check the upload: `pip install --pre cryospectra==0.3.0rc1` in a fresh environment.
4. Publish the release. Its notes cover every pull request since the last release, pre-releases
   included:

   ```bash
   last=$(gh release list --exclude-pre-releases --exclude-drafts --limit 1 --json tagName --jq '.[0].tagName')
   gh release create v0.3.0 --generate-notes --notes-start-tag "$last"
   ```

   For the first release, there is no earlier one: leave out `--notes-start-tag`.

`gh release create` tags the latest commit on `main`. To check the notes before publishing, add
`--draft`, then publish from the release page or with `gh release edit v0.3.0 --draft=false`.
