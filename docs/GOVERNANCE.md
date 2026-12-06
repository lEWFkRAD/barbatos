# Barbatos — collaboration governance

Barbatos is the Modesty engine (formerly Kiln). Collaboration runs through the
Modesty collaboration setup (Jeff + Nicho + Glizzy, 2026-12-06):

- **Work happens on Gitea** (https://git.onyxisystems.com/modesty/barbatos);
  GitHub is the synced upstream managed by Jeff + Kip. Do not push the same
  branch to both sides.
- **No direct push to `main`.** Branch (`jeff/...`, `nicho/...`, `glizzy/...`,
  `agy/...`), open a PR, Jeff reviews and merges. Squash merge.
- **No secrets in the repo, ever.** No keys, tokens, or credentials in code,
  issues, or PRs.
- This repo is public + MIT (Jeff's decision, 2026-12-03). Anything that must
  stay private does not go here — flag it to Jeff first.
