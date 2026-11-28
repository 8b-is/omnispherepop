# Governance

Omnispherepop is built with [8b.is](https://8b.is) and
[Standard Galactic](https://github.com/standardgalactic).

Copyright in the code is held by its contributors under `MIT OR Apache-2.0`.
`OWNERS.toml` names the maintainers and the homes this project is published to, and
`scripts/sync-owners.sh --check` fails on drift.

## Maintainer council

Maintainers are listed in `OWNERS.toml`. Day-to-day changes follow lazy consensus:
a change may merge after 72 hours without objection.

Unanimous consent of all maintainers is required for:

- License change
- Project rename
- Trademark or brand change
- Adding or removing a maintainer
- Relicensing or commercial redistribution terms
- Release-signing key rotation

## Maintainers

Additional maintainers may be added by unanimous consent. Maintainers get merge
rights; they do not get ownership of the copyright, which stays with contributors.

## Contributions

Inbound contributions are accepted under the project license (`MIT OR Apache-2.0`)
and require a DCO sign-off (`git commit -s`). Corporate contributors sign the
lightweight CLA in `CLA.md`.

## Commercial terms

Any hosted service, managed offering, or revenue arrangement is governed by a
private agreement between the maintainers and is not part of this public repository.

## Anti-deadlock rules

- No maintainer may relicense to a non-permissive license unilaterally.
- No maintainer may rename the project unilaterally.
- No maintainer may sell or assign the project's marks unilaterally.
- No maintainer may block a security patch: security hotfixes bypass lazy consensus,
  merge on one maintainer's approval, and are reported to the council within 24
  hours.
- No maintainer may be removed without their own consent plus every other
  maintainer, so no hostile ouster and no hostage-taking.

## Trademarks

See `TRADEMARK.md`. Code is forkable; the name is not.