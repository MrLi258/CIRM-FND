<!-- OPENAI_CODEX_IMAGE_SKILL_START -->
## Image Generation Routing

For raster image generation or editing, use `$openai-codex-image-skills` as the default route through the configured Provider. Follow its `SKILL.md` and `references/mcp-display.md` for supported execution paths, result handling, and final delivery. Honor an explicitly requested alternative tool when available and authorized.

Use the normal coding workflow for editable SVG, HTML, CSS, and Canvas. These routing rules do not override higher-priority instructions, tool contracts, permissions, or safety policies.
<!-- OPENAI_CODEX_IMAGE_SKILL_END -->

## CIRM-FND research continuity

- For research, experiment, or review work in this repository, start with `docs/research_handoff/README.md`, `CURRENT_STATE.md`, `DECISIONS.md`, and `OPEN_QUESTIONS.md`. Read detailed evidence as needed. Historical `STATUS.md` entries are dated records, not necessarily current status.
- Local completed results and actual run manifests are the factual source. The dated handoff archive is an immutable evidence snapshot. ChatGPT reviews are suggestions, not experiment results or new human authorization.
- Maintain these documents after material results, code/protocol changes, or user decisions. Run `.venv/Scripts/python.exe scripts/refresh_research_handoff.py` after updating the human-reviewed background/decision/question files. This refresh reads saved metadata only; it does not launch training or send messages.
- Preserve the intended domain-agnostic reasoning experts. Do not reinterpret them as domain-specific experts. Distinguish model design, code implementation, measured evidence, and hypotheses.
- Keep frozen/truncated and fine-tuned/full-text experiments separate. Preserve actual batch, seed, split, source hash, checkpoint selection, and precision. Full text uses independent encoder windows, not unbounded global RoBERTa attention. Never invent cross-seed SD for a single seed or treat the last live batch as the selected best checkpoint.
- GitHub is the only channel for future Codex and web ChatGPT research handoffs. The user-selected repository is `https://github.com/MrLi258/CIRM-FND` (default branch `main`); see `docs/research_handoff/route.json`. Locate each handoff by a commit SHA verified on GitHub and by paths in that commit, starting with `docs/research_handoff/HANDOFF_CURRENT.md`. A local HEAD or a mutable branch URL does not identify a published snapshot.
- Keep each substantive review in `docs/research_handoff/rounds/` with the reviewed commit SHA, evidence paths, and verification status. Save accepted decisions in `docs/research_handoff/DECISIONS.md`. If web ChatGPT has read-only repository access, it cannot write the review back; an authorized actor must record it through GitHub. Confirm the review exists on GitHub before claiming it has been returned. Adopt suggestions only within the user's existing task authorization.
- The former native ChatGPT conversation, research Page, and receipts are historical. Retain those records; do not send handoffs to native threads, retrieve their responses as the handoff route, or write to the old Page. Maintain GitHub records during active project work; do not set up background sync. If a commit cannot be published or read back, record that state and continue local work.
- Documentation or review maintenance must not interrupt the visible training terminal, alter the running queue, use GPU diagnostics, or start proposed experiments. Existing user instructions about preserving progress, a single seed first, and measured memory/throughput tuning remain in force.
