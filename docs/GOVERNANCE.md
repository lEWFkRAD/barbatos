# Governance — Barbatos in the Modesty collaboration

Barbatos is the **engine layer** of the Modesty stack (the inference engine
serving onyx :8012). Jeff, Nicho, and Glizzy collaborate on it through the
shared workspace on SHATNER (`modesty-collab/barbatos`) under the same rules
as the harness repo (`lEWFkRAD/modesty-dev`, see its docs/GOVERNANCE.md):

- No direct pushes to `main` by collaborators — branch + PR + review.
  Branch names: `jeff/<slug>`, `nicho/<slug>`, `glizzy/<slug>`.
- @lEWFkRAD owns everything (`.github/CODEOWNERS`) and reviews.
- **No auto-deploy:** merging never restarts the engine. The onyx engine is
  rebuilt/restarted by Jeff manually, especially while other agents have
  uncommitted engine work in flight — check before touching the live tree.
- No secrets in the repo, ever.
- This repo is public + MIT by Jeff's decision (2026-12-03, as `kiln`,
  since renamed `barbatos`). Collaboration work that is not ready to be
  public does not go on a public branch here — flag it for Jeff first.
