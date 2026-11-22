# eightzoom local fast-fold practice — implementation plan

> Execute continuously. The user explicitly asked to choose a sensible implementation and build it without design approval pauses.

**Goal:** A double-click Windows launcher opens a genuinely playable local eight-seat poker application, with quick fold/table change, real AI actions, legal bets, visible cards, hand history and session results.

**Architecture:** React/Vite produces offline static assets under `web/dist`. A new Rust `zoom8-fit web` command serves loopback HTTP, holds the authoritative session and calls the existing engine, frozen fitted strategy and opponent-profile planner. Existing binaries and model weights remain untouched. Never make poker rules or money changes in the browser.

**Visual specification:** generated full-screen concept `exec-6795abc3-b7f5-4ce2-aedd-b29f6fbc4a82.png`: charcoal background, emerald oval felt and padded rail, compact seats, ivory dynamic cards, quiet right-hand history rail, bottom controls with amber fast-fold and emerald raise. Deliberate corrections: exactly eight seats including Hero (the concept mistakenly has nine), no currency symbols, no fake window buttons or seeded result metrics. Generate a blank felt/rim production asset separately. Dynamic cards, chip denominations, dealer, icons and text use accessible code-native primitives for exact live updates. Desktop primary, responsive compact/mobile continuation.

## Contract

- `GET /api/state` returns current snapshot; `GET /api/history` returns completed hand records.
- `POST /api/session` JSON `{pool: "mixed"|"tight"|"loose"|"pressure"|"self-play", stack_mode:"mixed"|"100", seed?:u64}` resets the practice session.
- `POST /api/action` JSON `{hand_id:u64,revision:u64,action:"fold"|"check_call"|"raise_to"|"fast_fold"|"next",amount_ticks?:u32}` validates identity and revision, applies one Hero action or starts the next hand. Fast-fold completes the old hand with a fold, charges its actual engine result once, and immediately deals a new table.
- `POST /api/step` JSON `{hand_id:u64,revision:u64}` applies one opponent action; used by paced frontend animation. Refuse when Hero is acting. All mutation replies return a full snapshot. Stale requests return409 without mutation.
- Snapshot: `hand_id,revision,table_id,hero_seat,button,street,board:string[],pot_ticks,to_act?:number,hand_over, seats:[{seat,id,name,position,stack_ticks,bet_ticks,status,cards?:string[]}], legal:{can_fold,can_check,to_call_ticks,min_raise_to_ticks?:number,max_raise_to_ticks?:number}, suggestion?:{action,amount_ticks?,label}, events:[{id,seat,street,action,amount_ticks,text}], result?:{hero_net_ticks,net_ticks,rake_ticks}, stats:{hands,net_ticks,wins,fast_folds}, config:{pool,stack_mode}, history:[{hand_id,table_id,hero_cards,board,hero_net_ticks,rake_ticks,events}]`.
- Card codes: `As`, `Td`, etc. Amounts are integer chip ticks:100ticks=1chip,200ticks=1BB. UI toggle chips/BB. Each hand is a fresh practice buy-in (Hero100BB; bots50–300BB in mixed mode), cumulative statistics report true net results.
- Hero seat0; button and opponent identities change between hands. Cards visible only to Hero until actual showdown; folded opponent cards and undealt board never leave the server.
- `next` requires terminal; normal Hero actions require Hero turn; illegal raise bounds must reject rather than engine-clamp. No mutation on failed requests.
- Loopback only, bounded HTTP input/read timeout, JSON mutation bodies and same-origin checks, static allowlist; no cloud/provider dependencies.

## Tasks

- [x] Backend: add real-engine contract tests first (red), then session and HTTP adapter, frozen-AI integration, ledger/revision/privacy and fast-fold tests (green). Owner backend worker; only new Rust modules, `zoom8fit.rs` dispatch and visibility-only practice helpers.
- [x] Frontend: build tokens/components from concept, exact eight-seat rendering, cards/chips, paced API loop, action validation, help/settings/history/export, result states and responsive layouts. Owner root; only `web/` and launcher.
- [x] Integration: Release tests/build; server/API end-to-end tests with actual binary; verify hands, folds, stale actions, reset, showdown privacy and conservation.
- [x] Browser: IAB first; Playwright fallback only if unavailable. Exercise full hands, quick fold before Hero turn, table change, betting, settings and history. Compare concept and screenshot; fix overlaps/overflow/control errors; verify 1536x1024,1366x768 and mobile.
- [x] Delivery: independent code review, frozen-assets checksum check, Windows launcher and built frontend, one concise final with launch link and screenshot. Commit and push feature branch.

## Review focus

Double clicks or stale tabs must never double-charge. Fast fold must account for posted blinds. UI must show no future cards. Invalid raises must not be silently clamped. Refresh/reconnect must recover authoritative state. Session reset must not leave in-flight old actions applied to a new hand. All request failures must release busy controls and show actionable feedback.

## Progress / rulings

- Existing linked worktree detected; new branch `feat/zoom8-web-practice` from `c233b60`.
- Baseline:226 Release tests passed in the immediately preceding milestone; preserved frozen models and binaries.
- User opted out of repeated confirmations; selected local web application with one-click launcher.
- Browser art uses a generated felt asset; exact playing-card faces and chips are code-native functional game components.

- Final verification:239 Release tests,3 frontend amount tests,TypeScript check and Vite production build passed. Actual API regression:24 fast folds,20 paced hands/406 actions/20 showdowns,20 raised-then-folded refunds and two-hand seeded reproducibility passed.
- Independent review:10,000 ordinary hands identical to baseline;5,000 random voluntary-fold/short-stack/all-in hands conserve chips.
- Browser: IAB used;1536x1024,1366x768 and390x844 tested. Real four-street play, illegal-size blocking, half-pot raise, BB conversion, reset, quick fold, history modal and JSON download exercised. Fixed mobile overflow/board-seat overlap and laptop board-Hero overlap. No browser errors.
- Launcher start/reuse/stop/restart verified. Desktop shortcut created. Runtime requires no Node or Rust installation. Session lives in server memory; latest200 hand records can be exported.
