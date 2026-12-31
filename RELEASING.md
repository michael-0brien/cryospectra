# Releasing

Releases are made from the command line with the [GitHub CLI](https://cli.github.com/). Publishing
a release builds the package and uploads it to PyPI (`.github/workflows/publish.yml`); the version
is read from the release's tag, so there is nothing to edit in the code.

## Pull requests

The release notes list the titles of the merged pull requests, grouped by label
(`.github/release.yml`), so write each title as a changelog entry ("Add the Fisher normalization to
`MultipoleBispectrum`") and give it one label:

| Label | Section |
| --- | --- |
| `breaking` | Breaking changes |
| `feature` | New features |
| `bug` | Bug fixes |
| `performance` | Performance |
| `documentation` | Documentation |
| `maintenance`, `dependencies` | Maintenance |
| `skip-changelog` | left out of the notes |

Create the labels once:

```bash
gh label create breaking --color B60205 --description "Changes the public API" --force
gh label create feature --color 0E8A16 --description "New functionality" --force
gh label create bug --color D93F0B --description "Fixes a bug" --force
gh label create performance --color 5319E7 --description "Faster or leaner" --force
gh label create documentation --color 0075CA --description "Docs and examples" --force
gh label create maintenance --color C5DEF5 --description "Tooling, CI, refactoring" --force
gh label create dependencies --color C5DEF5 --description "Dependency updates" --force
gh label create skip-changelog --color EEEEEE --description "Left out of the release notes" --force
```

## A release

From an up-to-date `main`:

```bash
gh release create v0.2.0 --generate-notes                     # a release
gh release create v0.3.0rc1 --generate-notes --prerelease     # a pre-release
gh release create v0.3.0 --generate-notes --draft             # a draft, to edit the notes first
```

`gh` creates the tag on `main`, and publishing the release starts the upload to PyPI. Versions
follow [PEP 440](https://peps.python.org/pep-0440/): `0.3.0rc1`, `0.3.0b1` and `0.3.0a1` are
pre-releases, which `pip install cryospectra` skips unless `--pre` is given. To check the notes
before publishing, make a draft and publish it from the release page, or with
`gh release edit v0.3.0 --draft=false`.
