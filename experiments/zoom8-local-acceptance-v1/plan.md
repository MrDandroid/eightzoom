# Local pre-server acceptance

**Goal:** Verify the current production update path on this computer before
any paid server or expanded training. User asks to establish implementation
confidence locally, then consider a server.

**Architecture:** Reuse the existing independently written bounded Zoom8
reference and actual Trainer checkpoint fixture. Add explicit atomic-update
coverage alongside the retained legacy mode. No production algorithm changes,
model updates, new training campaign, purchases or resource-limit changes.
Existing isolated E-drive worktree is retained; execute inline.

- [x] Parameterize the exact per-iteration reference fixture and run both
  legacy and production atomic modes over the same three seeds.
- [x] Parameterize the actual checkpoint/resume fixture; ensure both active
  and restarted trainers keep the selected update mode.
- [x] Run the complete relevant Rust suites, including independent update
  and four-street pipeline integration tests, and Python guard tests.
- [x] Check unchanged production source/model bindings; publish one finite
  acceptance matrix with explicit local-vs-server scope. No automatic rental.
