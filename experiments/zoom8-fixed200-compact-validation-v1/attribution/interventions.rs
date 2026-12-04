use super::Action;

/// Applies the registered diagnostic only to Hero. All money arguments are ticks;
/// stack_cap is the maximum raise-to total this street, including street_commit.
pub fn decide(
    mode: usize, changed: &mut bool, street: usize, hero_actor: bool, raw_index: usize,
    menu: &[Action], stack_cap: u32, price: u32, supported: bool,
) -> usize {
    if !hero_actor || mode == 0 { return raw_index; }
    let replacement = match mode {
        1 if !*changed && street == 0
            && matches!(menu[raw_index], Action::RaiseTo(to) if to == stack_cap) => {
            menu.iter().enumerate().filter_map(|(i,action)| match action {
                Action::RaiseTo(to) if *to < stack_cap => Some((*to,i)),
                _ => None,
            }).min().map(|(_,i)| i)
        }
        2 if street > 0 && !supported => {
            let passive = menu.iter().position(|action| match action {
                Action::CheckCall => price == 0,
                Action::Fold => price > 0,
                _ => false,
            }).expect("legal menu lacks required check or fold");
            Some(passive)
        }
        1 | 2 => None,
        _ => panic!("unknown diagnostic mode"),
    }.unwrap_or(raw_index);
    *changed |= replacement != raw_index;
    replacement
}
