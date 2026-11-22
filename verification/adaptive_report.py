"""Validate paired Adaptive V1 evidence and render the budget results as PNGs."""
import html
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from teacher_audit import decks, digest, scramble


BUDGETS = [20, 300, 1000, 3000]
TITLES = ["20 ms", "300 ms", "1 秒", "3 秒"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_between(previous, following):
    total = 0
    hands = 0
    variance = 0.0
    for old, new in zip(previous, following, strict=True):
        assert [old[k] for k in ("lineup", "pool", "market")] == [new[k] for k in ("lineup", "pool", "market")]
        deltas = []
        for a, b in zip(old["net_ticks_by_arm"], new["net_ticks_by_arm"], strict=True):
            assert a[:3] == b[:3], "the three frozen policies must replay identically across budgets"
            deltas.append(b[4] - a[4])
        n = len(deltas)
        total += sum(deltas)
        hands += n * 48  # Six decks per cluster and eight hero rotations.
        mean = sum(deltas) / n
        variance += n / (n - 1) * sum((d - mean) ** 2 for d in deltas)
    scale = 100 / 200 / hands
    change = total * scale
    half = 1.96 * math.sqrt(variance) * scale
    return {"mean": change, "lower95": change - half, "upper95": change + half, "paired_hands": hands}


def seed_check(rows, diag, protocol):
    args = rows[0]["inputs"]
    domain = int(args["deck_domain"], 16)
    offset = int(args["deal_seed_domain"], 16)
    final = {scramble(domain ^ offset ^ (i << 48) ^ (j << 40) ^ n)
             for i in range(11) for j in range(7) for n in range(args["deals_per_cell"])}
    assert len(final) == rows[0]["deck_count"]
    for old, n, pools in [(0x96AB75C12FF0D834, 3600, 7), (0xD02F5A9187E34C16, 1800, 7),
                          (0x7195F126EF6DBA84, 3600, 6), (0x45381CD6159DEF77, 1800, 6)]:
        assert final.isdisjoint(decks(old, n, pools))
    cases = {case["frozen"]["hand_key"] for case in diag["cases"]}
    assert final.isdisjoint(cases)
    assert f"{domain:016x}" == protocol["deck_domain"]
    return {"final_decks": len(final), "prior_benchmark_and_historical_case_overlaps": 0}


def summarize(benchmarks, isolated):
    summary = []
    for tier, data in enumerate(benchmarks):
        results = data["overall"]["paired_bb100"]
        pair = "adaptive_minus_teacher"
        groups = {f"{axis}/{name}": value["paired_bb100"][pair]
                  for axis in ("by_pool", "by_depth", "by_street_conditional") for name, value in data[axis].items()
                  if "paired_bb100" in value}
        groups.update({f"market/{item['seed']}":item['results']['paired_bb100'][pair] for item in data['by_market']})
        major = [name for name, value in groups.items() if value["upper95"] is not None and value["upper95"] < -15]
        uncertain = [name for name, value in groups.items() if value["lower95"] is None or value["lower95"] <= -15]
        risk = data["terminal_risk"]
        eng = isolated["isolated_adaptive_latency"][tier]
        stats = data["policy_decisions"]["adaptive"]["overall"]
        risk_ok = all(risk["adaptive"]["cvar10_bb"] >= risk[r]["cvar10_bb"] - 2
                      and risk["adaptive"]["worst_hand_bb"] >= risk[r]["worst_hand_bb"] - 25 for r in ("teacher", "student"))
        superiority = results["adaptive_minus_v1"]["lower95"] > 0
        diversity = data["excluding_loose_passive"]["paired_bb100"]["adaptive_minus_v1"]["lower95"] > 0
        comparison_ok = results[pair]["lower95"] > -5 and results["adaptive_minus_student"]["lower95"] > -5
        enough = data["inputs"]["deals_per_cell"] >= 1200
        speed_ok = eng["p99_us"] <= BUDGETS[tier] * 1000 + 1000
        fail = bool(major or not risk_ok or not speed_ok or results[pair]["upper95"] < -5
                    or results["adaptive_minus_student"]["upper95"] < -5 or results["adaptive_minus_v1"]["upper95"] < 0)
        advance = not fail and not uncertain and enough and comparison_ok and superiority and diversity
        summary.append({"budget_ms": BUDGETS[tier], "adaptive_minus_teacher": results[pair],
                        "adaptive_minus_v1": results["adaptive_minus_v1"],
                        "adaptive_minus_student": results["adaptive_minus_student"],
                        "adaptive_minus_teacher_high": results["adaptive_minus_teacher_high"],
                        "teacher_high_minus_teacher": results["teacher_high_minus_teacher"],
                        "loose_aggressive_minus_teacher": data["by_pool"]["loose-aggressive"]["paired_bb100"][pair],
                        "cvar10_bb": risk["adaptive"]["cvar10_bb"], "worst_hand_bb": risk["adaptive"]["worst_hand_bb"],
                        "major_regressions": major, "unresolved_subgroup_bounds": uncertain,
                        "isolated_latency": eng, "benchmark_latency": stats["latency"],
                        "decisions": stats["decisions"], "model_sensitive": stats["model_sensitive"],
                        "timeouts": stats["timeouts"], "completed_draws": stats["samples"],
                        "passed_risk": risk_ok, "passed_latency": speed_ok, "sufficient_admission_sample": enough,
                        "verdict": "FAIL" if fail else "PASS" if advance else "INCONCLUSIVE"})
    return summary


CSS = """
* {box-sizing:border-box} body{margin:0;background:#fff;color:#152230;font-family:"Microsoft YaHei",sans-serif}
main{margin:38px 45px} h1{font-size:30px;margin:0 0 12px} p{font-size:15px;color:#475569;margin:10px 0 18px;line-height:1.55}
table{width:100%;border-collapse:collapse;table-layout:fixed} th,td{text-align:left;padding:16px 10px;border-bottom:1px solid #dce3ea;font-size:16px}
th{background:#eaf0f6;font-size:15px} small{display:block;color:#526278;margin-top:5px} .bad{color:#9e3331}.good{color:#126138}
td:first-child, th:first-child{width:110px} svg text {font-family:"Microsoft YaHei",sans-serif;fill:#425466}
"""


def render_html(output, title, content, height):
    chrome = Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
    if not chrome.exists():
        chrome = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    local = output.with_suffix(".html")
    local.write_text(f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>{CSS}</style><main>{content}</main>', encoding="utf-8")
    with TemporaryDirectory(prefix="adaptive-screenshot-") as browser:
        run = subprocess.run([str(chrome), "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                              f"--user-data-dir={browser}", f"--window-size=1190,{height}",
                              f"--screenshot={output.resolve()}", local.resolve().as_uri()],
                             capture_output=True, timeout=40, creationflags=subprocess.CREATE_NO_WINDOW)
    assert run.returncode == 0 and output.read_bytes().startswith(b"\x89PNG"), run.stderr.decode(errors="replace")


def display_interval(pair):
    style = 'bad' if pair['upper95'] < 0 else 'good' if pair['lower95'] > 0 else ''
    return f'<strong class="{style}">{pair["mean"]:+.2f}</strong><small>[{pair["lower95"]:+.2f}, {pair["upper95"]:+.2f}]</small>'


def budget_image(work, summary, deals):
    cells = []
    for label, row in zip(TITLES, summary):
        major, uncertain = len(row['major_regressions']), len(row['unresolved_subgroup_bounds'])
        cells.append(f'<tr><td><b>{label}</b></td><td>{display_interval(row["adaptive_minus_teacher"])}</td>'
                     f'<td>{display_interval(row["loose_aggressive_minus_teacher"])}</td>'
                     f'<td>{major} 项明确<small>{uncertain} 项下界越线</small></td>'
                     f'<td>P95 {row["isolated_latency"]["p95_us"]/1000:.2f} ms<small>P99 {row["isolated_latency"]["p99_us"]/1000:.2f} ms</small></td></tr>')
    render_html(work / "adaptive-budget-results.png", "Adaptive Decision Engine V1", '<h1>四档预算的独立终验</h1>'
                f'<p>相对冻结 Teacher，单位 BB/100，括号为 95% 配对置信区间。每档 {deals:,} 个相同新牌序。</p>'
                '<table><thead><tr><th>计算预算</th><th>对战收益</th><th>松凶对手收益</th><th>重大退步</th><th>Windows 决策耗时</th></tr></thead>'
                + '<tbody>' + ''.join(cells) + '</tbody></table>'
                '<p>重大退步按预设 −15 BB/100 分组界限判断。耗时来自本地隔离实测，预算是上限。</p>', 535)


def curve_image(work, diag):
    case = max((c for c in diag['cases'] if len(c['adaptive_forced_highest']['decision']['checkpoints']) >= 6),
               key=lambda c: c['adaptive_forced_highest']['decision']['elapsed_us'])
    data = case['adaptive_forced_highest']['decision']['checkpoints']
    slots = [i for i, action in enumerate(data[-1]['actions']) if action is not None]
    slot = max(slots, key=lambda i: max(abs(model[i]['mean_bb']) for model in data[-1]['paired_delta_to_student_bb'] if model[i]))
    series = [[(point['elapsed_us'] / 1000, point['paired_delta_to_student_bb'][j][slot]) for point in data] for j in range(3)]
    ymin = min(0., *(a['interval95_bb'][0] for s in series for _, a in s if a and a['interval95_bb']))
    ymax = max(1., *(a['interval95_bb'][1] for s in series for _, a in s if a and a['interval95_bb']))
    xmax = max(x for s in series for x, _ in s)
    xp = lambda x: 76 + x / xmax * 965
    yp = lambda y: 365 - (y - ymin) / (ymax - ymin) * 312
    colors = ['#285da8', '#ab5137', '#24745e']
    svg = ['<svg width="1095" height="435" viewBox="0 0 1095 435" aria-label="EV convergence">']
    for v in range(6):
        y = ymin + v / 5 * (ymax - ymin)
        svg.append(f'<line x1="76" x2="1041" y1="{yp(y):.2f}" y2="{yp(y):.2f}" stroke="#dce3ea"/>')
        svg.append(f'<text x="68" y="{yp(y)+4:.2f}" text-anchor="end" style="font-size:13px">{y:+.1f}</text>')
        x = v / 5 * xmax
        svg.append(f'<text x="{xp(x):.2f}" y="390" text-anchor="middle" style="font-size:13px">{x:.1f}</text>')
    for model, (s, color) in enumerate(zip(series, colors)):
        valid = [(x, a) for x, a in s if a and a['interval95_bb']]
        bands = [(x, a['interval95_bb'][0]) for x, a in valid] + [(x, a['interval95_bb'][1]) for x, a in reversed(valid)]
        points = ' '.join(f'{xp(x):.1f},{yp(y):.1f}' for x, y in bands)
        svg.append(f'<polygon points="{points}" fill="{color}" opacity="0.10"/>')
        line = ' '.join(f'{xp(x):.1f},{yp(a["mean_bb"]):.1f}' for x, a in valid)
        svg.append(f'<polyline points="{line}" stroke="{color}" stroke-width="3" fill="none"/>')
        label = html.escape(data[-1]['models'][model])
        svg.append(f'<text x="{95+260*model}" y="30" style="fill:{color};font-size:16px">{label}</text>')
    svg.extend(['<text x="95" y="16" style="font-size:12px">相对 Student B 的配对 EV，BB</text>',
                '<text x="558" y="421" text-anchor="middle" style="font-size:15px">累计决策时间，毫秒</text></svg>'])
    raw = data[-1]['actions'][slot]
    sized = f'加注到 {raw["RaiseTo"]/200:g} BB' if isinstance(raw, dict) else {'Fold':'弃牌','CheckCall':'过牌或跟注'}[raw]
    render_html(work / 'adaptive-ev-convergence.png', '配对 EV 收敛',
                f'<h1>同一历史局面，三种假设的 EV 随算力变化</h1><p>选取强制分析耗时最长的历史局面。动作 {sized}。阴影为各模型内部的名义 95% 区间。</p>' + ''.join(svg), 615)


def main():
    work = Path(sys.argv[1]).resolve()
    frozen = load(work / "frozen.json")
    budgets = [load(work / f"final-{i}.json") for i in range(4)]
    config = load(work / "config.json")
    assert frozen['executable_sha256'] == digest(work / 'delivery.exe')
    assert frozen['config_sha256'] == digest(work / 'config.json')
    assert [r['inputs']['budget_ms'] for r in budgets] == BUDGETS
    assert all(r['inputs']['split'] == 'Final' and r['inputs']['deals_per_cell'] == frozen['deals_per_cell']
               and r['illegal_actions'] == 0 and r['settlement_conservation_failures'] == 0
               and r['adaptive_config'] == config and r['student_artifact_sha256'] == frozen['student_sha256'] for r in budgets)
    math = load(work / 'math.json')
    assert math['mismatch_count'] == 0
    isolated = load(work / 'isolated-profile.json')
    diag = load(work / 'diagnostics.json')
    assert diag['case_count'] == 49 and isolated['platform'] == 'windows' and isolated['release']
    proof = seed_check(budgets, diag, frozen)
    rows = summarize(budgets, isolated)
    comparisons = [paired_between(a['paired_deck_clusters'], b['paired_deck_clusters']) for a, b in zip(budgets, budgets[1:])]
    probes = [c['component_probes'] for c in diag['cases'] if c['component_probes']]
    factors = {k: {'cases': len(probes), 'same_draw_rank_changes': sum(any(c[k]['comparison_at_common_checkpoint']['rankings_changed_by_model'])
                                                                      for c in probes if c[k]['comparison_at_common_checkpoint']),
                   'final_action_changes': sum(c[k]['action_changed_from_full'] for c in probes)}
               for k in ('legacy_range', 'legacy_response', 'fixed_hero_continuation')}
    final = {'format':'zoom8-adaptive-v1-final-report','frozen':frozen,'budget_summary':rows,
             'overall_verdict':'PASS' if any(r['verdict']=='PASS' for r in rows) else 'FAIL' if all(r['verdict']=='FAIL' for r in rows) else 'INCONCLUSIVE',
             'paired_adjacent_budget_differences_bb100':comparisons,'independent_deck_proof':proof,
             'historical_49_summary':diag['summary'],'historical_49_by_tier':diag['tier_summary'],'same_draw_case_probes':factors,
             'historical_diagnostics_sha256':digest(work/'diagnostics.json'),
             'historical_fixture_sha256':diag['input_sha256'],'math':math,'isolated_profile':isolated,
             'frozen_baseline_windows_profile':load(work/'frozen-baseline-windows.json'),'benchmark_by_tier':budgets,
             'strategy_scope':'Offline synthetic benchmark with distinct planning and match agents. The 49 historical cases are diagnostics only.'}
    (work / 'adaptive-v1-final.json').write_bytes((json.dumps(final,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
    budget_image(work, rows, budgets[0]['deck_count'])
    curve_image(work, diag)
    print(final['overall_verdict'], 'written to', work)


if __name__ == '__main__':
    main()
