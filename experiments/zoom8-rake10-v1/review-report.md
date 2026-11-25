# 10BB self-play profile review

No blocking findings in the scoped diff against `ffe429d`.

- Both current CLI paths build their configuration through `pilot::load_config` and `Config::target`. New `pilot` runs start with an empty store, and `Session::open` passes the embedded 10BB game into the native trainer and averaging profile. Native traversals pass that game into `State`, which carries the cap into settlement. The limit is applied once to the matched pot at 2,000 ticks. The 5% rake rate, preflop exemption, blinds, live straddle, stacks, and sizing are preserved.
- `continue` compares the full parent configuration before bundle loading, child directory creation, or writes. In-place `pilot --resume` checks the full config under the existing lock before loading a checkpoint or publishing aliases. The distinct config format and game cap both distinguish the new run. The diff leaves the native 5BB defaults, Teacher and baseline sources, and historical tracked artifacts intact.
- The supplied green log records 20 passing tests. I reviewed the recorded output and source without rerunning tests or builds or loading production models. The side-pot fixture verifies the hand-wide cap and unmatched refund at a capped pot. The unchanged native matched-pot calculation separately establishes that unmatched chips are excluded from the rake base.
