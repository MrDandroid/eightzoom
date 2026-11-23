"""Supplemental integer-settlement and invested Fold audit on legal 8-seat replays.

Run from the repository root with python -m verification.action_oracle.audit_math.
Amounts are ticks (200 per original big blind). The bridge exports its frozen baselines. Neural Q/average-policy readout runs separately.
"""
from collections import Counter
import json
import random

from .experiment import BRIDGE, OUT, guard, lines, run, write, write_lines
from .math_ref import settle
from .state_ref import State


def deck_for(seed, royal=False):
    deck = random.Random(seed).sample(range(52), 52)
    if royal:
        board = [32, 36, 40, 44, 48]
        rest = [card for card in deck if card not in board]
        deck = rest[:16] + board + rest[16:]
    return deck


def seat_at(button, relative):
    return (button + relative) % 8


def preflop(state, live, opening):
    opened = False
    while not state.terminal and state.street == 0:
        if state.actor not in live:
            state.apply({'kind': 'fold'})
        elif not opened:
            state.apply({'kind': 'raise', 'to': opening})
            opened = True
        else:
            state.apply({'kind': 'call'})
    assert state.street == 1 and set(state.live) == live


def finish_by_calling(state):
    while not state.terminal:
        state.apply({'kind': 'call'})


def request(case_id, seed, state):
    return {'id': case_id, 'seed': seed, 'deck': state.deck, 'button': state.button,
            'stacks': state.initial, 'actions': list(state.actions)}


def terminal_cases():
    result = []
    position_order = [1, 4, 6, 0, 7, 5, 3, 2]
    for players in range(2, 9):
        for variant in range(4):
            royal = variant % 2 == 1
            shove = variant >= 2
            seed = 7411810 + 1153 * players + 373 * variant
            button = seed % 8
            live = {seat_at(button, p) for p in position_order[:players]}
            stacks = [20000] * 8
            if shove:
                depths = [40000, 10000, 12901, 16003, 19007, 22009, 27011, 34013]
                for pos, chips in zip(position_order, depths):
                    stacks[seat_at(button, pos)] = chips
            state = State(deck_for(seed, royal), button, stacks)
            # Opening to 801 creates a legal off-menu bet and odd-tick pots.
            preflop(state, live, 801 if royal else 800)
            if shove:
                state.apply({'kind': 'raise', 'to': state.bounds()[1]})
            finish_by_calling(state)
            tag = ('flop_shove' if shove else 'checkdown') + ('_royal' if royal else '_random')
            result.append(request(f'{players}way-{tag}', seed, state))
    for raise_first in (False, True):
        seed = 8140208 + int(raise_first)
        state = State(deck_for(seed), seed % 8, [20000] * 8)
        if raise_first:
            state.apply({'kind': 'raise', 'to': 20000})
        while not state.terminal:
            state.apply({'kind': 'fold'})
        result.append(request(f'no-flop-{"shove" if raise_first else "straddle"}', seed, state))
    return result


def side_fold_cases():
    cases, terminal = [], []
    for i, button in enumerate([0, 3, 5, 7]):
        seed = 0x19B9400 + 10007 * i
        live = {seat_at(button, p) for p in [0, 1, 4, 6]}
        depths = [200, 50, 100, 100, 100, 100, 150, 100]
        stacks = [depths[(seat - button) % 8] * 200 for seat in range(8)]
        state = State(deck_for(seed), button, stacks)
        preflop(state, live, 800)
        # SB's all-in caps its main pot. The last raise builds the side pot.
        for position, action in [(1, {'kind': 'raise', 'to': 9200}), (4, {'kind': 'call'}),
                                 (6, {'kind': 'call'}), (0, {'kind': 'raise', 'to': 18400}),
                                 (4, {'kind': 'call'})]:
            assert state.actor == seat_at(button, position)
            state.apply(action)
        hero = seat_at(button, 6)
        assert state.actor == hero and state.total[hero] == 10000 and state.to_call() == 9200
        case = request(f'side-fold-{i}', seed, state)
        case['case_metadata'] = {
            'kind': 'side_fold', 'street': state.street, 'players': len(state.live),
            'depth_bb': 150, 'pressure': 2, 'facing_bet': True, 'deck_cluster': seed,
            'actor_position': 6, 'hero_seat': hero, 'starting_depths_bb': [n // 200 for n in stacks],
            'reference_semantics': 'Exact Fold full-hand net; 50–200BB mixed-depth off-training-profile diagnostic',
        }
        cases.append(case)
        state.apply({'kind': 'fold'})
        finish_by_calling(state)
        terminal.append(request(case['id'] + '-terminal', seed, state))
    return cases, terminal


def bridge(stem, requests, suffix):
    input_path = OUT / f'{stem}-requests.jsonl'
    output_path = OUT / f'{stem}-{suffix}.jsonl'
    write_lines(input_path, requests)
    run([BRIDGE, 'zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast', 'action-oracle',
         '--input', input_path, '--output', output_path], stem + '-bridge', 60)
    rows = lines(output_path)
    assert [r['id'] for r in rows] == [r['id'] for r in requests]
    return rows


def validate_terminal(req, row):
    state = State.replay(req)
    assert row['terminal'] and state.terminal
    assert (row['contributions'], row['folded'], row['board'], row['evaluation_only']['holes']) == (
        state.total, state.folded, state.board, state.holes)
    expected = settle(state.total, state.folded, state.holes, state.board, state.button,
                      flop_seen=bool(state.board))
    assert expected['utilities'] == row['engine_utilities'], (req['id'], expected, row['engine_utilities'])
    assert expected['rake'] == row['engine_rake'], (req['id'], expected, row['engine_rake'])
    assert sum(expected['utilities']) + expected['rake'] == 0
    remainder = [((p['gross'] - p['rake']) % len(p['winners'])) for p in expected['pots']]
    return {'id': req['id'], 'players_at_terminal': len(state.live), 'board': state.board,
            'rake_ticks': expected['rake'], 'total_refunded_ticks': sum(expected['refunds']),
            'dead_money_ticks': sum(c for c, folded in zip(state.total, state.folded) if folded),
            'pots': expected['pots'], 'odd_chips_distributed': sum(remainder),
            'engine_utilities': row['engine_utilities'], 'independent_utilities': expected['utilities']}


def main():
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    terminals = terminal_cases()
    rows = bridge('math-audit', terminals, 'results')
    receipts = [validate_terminal(r, s) for r, s in zip(terminals, rows)]
    side, finishes = side_fold_cases()
    write_lines(OUT / 'side-fold-cases.jsonl', side)
    roots = bridge('side-fold', [{k: v for k, v in r.items() if k != 'case_metadata'} for r in side], 'snapshots')
    write_lines(OUT / 'side-fold-observations.jsonl', [r['observation'] for r in roots])
    finals = bridge('side-fold-terminal', finishes, 'results')
    answers = []
    for case, snap, finish, final in zip(side, roots, finishes, finals):
        state = State.replay(case)
        hero = state.actor
        assert snap['actor'] == hero and snap['contributions'] == state.total
        assert snap['to_call'] == 9200 and snap['n_raises'] == 2 and snap['allin'][seat_at(snap['button'], 1)]
        assert any(a['kind'] == 'fold' for a in snap['legal_actions'])
        receipt = validate_terminal(finish, final)
        assert len(receipt['pots']) >= 2 and receipt['engine_utilities'][hero] == -state.total[hero]
        answers.append({'case_id': case['id'], 'hero': hero, 'prior_commitment_ticks': state.total[hero],
                        'to_call_ticks': snap['to_call'], 'root_contributions': state.total,
                        'exact_fold_ticks': -state.total[hero], 'exact_fold_bb': -state.total[hero] / 200,
                        'exact_action_values_bb': {'0': -state.total[hero] / 200},
                        'terminal_receipt': receipt})
    write_lines(OUT / 'side-fold-references.jsonl', answers)
    coverage = {
        'live_players_at_terminal': dict(sorted(Counter(r['players_at_terminal'] for r in receipts).items())),
        'no_flop_terminals': sum(not r['board'] for r in receipts),
        'capped_rake_terminals': sum(r['rake_ticks'] == 1000 for r in receipts),
        'unmatched_refund_terminals': sum(r['total_refunded_ticks'] > 0 for r in receipts),
        'dead_money_terminals': sum(r['dead_money_ticks'] > 0 for r in receipts),
        'side_pot_terminals': sum(len(r['pots']) > 1 for r in receipts),
        'royal_tie_terminals': sum('royal' in r['id'] for r in receipts),
        'odd_chip_terminals': sum(r['odd_chips_distributed'] > 0 for r in receipts),
    }
    assert all(coverage.values()) and all(coverage['live_players_at_terminal'][n] == 4 for n in range(2, 9))
    summary = {'integer_engine_matches': len(receipts), 'side_fold_terminal_matches': len(answers),
               'side_fold_targets_bb': [a['exact_fold_bb'] for a in answers], 'coverage': coverage}
    write(OUT / 'math-audit-summary.json', dict(summary, cases=receipts, side_fold_references=answers))
    print(json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
