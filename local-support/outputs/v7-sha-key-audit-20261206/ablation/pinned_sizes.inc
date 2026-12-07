pub fn sizing_by_name(name: &str) -> Option<BetSizing> {
    match name {
        "tiny" => Some(BetSizing::tiny()),
        "pluribus" | "paper" => Some(BetSizing::pluribus_blueprint()),
        "local" => {
            use nlhe::abstraction::Menu;
            let m = Menu::new;
            let pre = [
                m(&[0.4, 0.6, 1.0, 2.0], true),
                m(&[0.75, 1.25], true),
                m(&[1.0], true),
                m(&[], true),
            ];
            let flop = [m(&[0.5, 1.0], true), m(&[1.0], true)];
            let late = [m(&[0.5, 1.0], true), m(&[1.0], true)];
            Some(BetSizing::new([&pre, &flop, &late, &late], [4, 3, 3, 3]))
        }
        "medium" => {
            // Between `local` and `paper`: 8 preflop opening sizes (~2–8.5bb), richer 3-bet and
            // flop menus; turn/river exactly as published.
            use nlhe::abstraction::Menu;
            let m = Menu::new;
            let pre = [
                m(&[0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0], true),
                m(&[0.5, 0.75, 1.0, 1.5], true),
                m(&[0.75, 1.25], true),
                m(&[], true),
            ];
            let flop = [m(&[0.33, 0.5, 1.0], true), m(&[0.5, 1.0], true)];
            let late = [m(&[0.5, 1.0], true), m(&[1.0], true)];
            Some(BetSizing::new([&pre, &flop, &late, &late], [4, 3, 3, 3]))
        }
        "adversarial" => {
            // Attacker menu for exploitability tests against a `medium` target (never a target
            // itself): tiny bets and near-min raises, sizes just past the target's pseudo-harmonic
            // midpoints, overbets, and one more raise per street than the target's tree allows.
            use nlhe::abstraction::Menu;
            let m = Menu::new;
            let pre = [
                m(&[0.05, 0.15, 0.3, 0.45, 0.7, 1.0, 2.0], true),
                m(&[0.05, 0.3, 0.6, 1.0, 2.0], true),
                m(&[0.05, 0.5, 1.0], true),
                m(&[0.05], true),
                m(&[0.05], true),
            ];
            let post = [
                m(&[0.05, 0.15, 0.25, 0.42, 0.7, 1.3, 2.5], true),
                m(&[0.05, 0.4, 1.0], true),
                m(&[0.05], true),
                m(&[0.05], true),
            ];
            Some(BetSizing::new([&pre, &post, &post, &post], [5, 4, 4, 4]))
        }
        _ => None,
    }
}

