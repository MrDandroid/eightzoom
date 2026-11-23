"""Frozen paired deck-cluster analysis; module name avoids stdlib shadowing.

Payoffs are BB per whole hand; reported effects are BB/100. Cluster IDs must
identify independent deck batches globally, *omitting training seed* when the
same decks are replayed across seeds. Normal intervals are approximate; fewer
than 30 clusters cannot pass. All cohort intervals are descriptive. Planning
accepts development/pilot calibration only, never final evaluation data.
"""
from collections import defaultdict
from math import ceil, floor, isfinite, sqrt
from statistics import NormalDist, mean, variance


MIN_CLUSTERS = 30
NORMAL = NormalDist()


def _numbers(values):
    values = [float(x) for x in values]
    if not values or not all(isfinite(x) for x in values):
        raise ValueError('Expected nonempty finite observations')
    return values


def _critical(alpha, family_size):
    if not 0 < alpha < 1 or not isinstance(family_size, int) or family_size < 1:
        raise ValueError('Invalid alpha or fixed comparison family size')
    return NORMAL.inv_cdf(1 - alpha / (2 * family_size))


def paired_cluster_ci(a, b, cluster_ids, *, alpha=.05, family_size=1):
    """Estimate B-A using equal-weight means of independent deck clusters.

    Repeated cases, seats and training seeds within a cluster remain correlated
    and are averaged before computing the standard error. The caller freezes
    cluster definition and sample size before final evaluation.
    """
    a, b, cluster_ids = _numbers(a), _numbers(b), list(cluster_ids)
    if len(a) != len(b) or len(a) != len(cluster_ids):
        raise ValueError('Paired arrays and cluster IDs must have equal lengths')
    z = _critical(alpha, family_size)
    groups = defaultdict(list)
    for x, y, cluster in zip(a, b, cluster_ids):
        groups[cluster].append((y - x) * 100)
    values = [mean(rows) for rows in groups.values()]
    n, estimate = len(values), mean(values)
    sample_variance = variance(values) if n > 1 else None
    se = sqrt(sample_variance / n) if n > 1 else None
    interval = [estimate-z*se, estimate+z*se] if se is not None else [None, None]
    sufficient = n >= MIN_CLUSTERS
    return dict(estimate_bb100=estimate, standard_error_bb100=se,
                sample_variance_bb100=sample_variance, ci95_bb100=interval,
                independent_clusters=n, paired_observations=len(a),
                cluster_means_bb100=values, alpha=alpha, family_size=family_size,
                interval_method='normal_approximation_paired_cluster_means',
                status='eligible_for_statistical_gate' if sufficient else 'inconclusive_insufficient_clusters',
                statistical_gate=bool(sufficient and estimate >= 25 and interval[0] > 0))


def tail_metrics(values):
    """Lower-return tails: exact 10% mass CVaR and worst ceil(N/10) mean.

    Fractional boundary mass prevents ties from silently expanding the tail.
    These are descriptive whole-hand payoffs, without causal street attribution.
    """
    values = sorted(_numbers(values))
    mass = len(values) / 10
    whole = floor(mass)
    tail_sum = sum(values[:whole])
    if mass > whole:
        tail_sum += (mass-whole) * values[whole]
    count = ceil(mass)
    return dict(hands=len(values), cvar10_bb=tail_sum/mass,
                worst10_mean_bb=mean(values[:count]), worst10_count=count,
                worst_hand_bb=values[0], mean_bb=mean(values))


def _comparisons(rows, *, family_size=1):
    policies = set(rows[0]['payoffs'])
    result = {}
    for baseline in ('A', 'fold', 'Teacher'):
        if baseline not in policies:
            continue
        result['B-'+baseline] = paired_cluster_ci(
            [r['payoffs'][baseline] for r in rows],
            [r['payoffs']['B'] for r in rows],
            [r['cluster_id'] for r in rows], family_size=family_size)
    return result


def summarize_records(records):
    """Validate fully matched records and preserve source/style/street cohorts.

    Required fields: seed, cluster_id, case_id, policy, payoff_bb, source,
    style, street. Optional seat defaults to 0. A/B are required; fold and
    Teacher are reported if present, with identical policy coverage everywhere.
    No policy-dependent street selection is accepted: labels must match within
    every paired hand. Street results describe entire terminal hand payoffs.
    """
    paired = {}
    for raw in records:
        for field in ('seed', 'cluster_id', 'case_id', 'policy', 'payoff_bb', 'source', 'style', 'street'):
            if field not in raw:
                raise ValueError('Missing record field: '+field)
        payoff = float(raw['payoff_bb'])
        if not isfinite(payoff):
            raise ValueError('Nonfinite payoff')
        key = (raw['seed'], raw['cluster_id'], raw['case_id'], raw.get('seat', 0))
        labels = (raw['source'], raw['style'], raw['street'])
        if key not in paired:
            paired[key] = dict(seed=raw['seed'], cluster_id=raw['cluster_id'],
                               case_id=raw['case_id'], seat=raw.get('seat', 0),
                               source=labels[0], style=labels[1], street=labels[2], payoffs={})
        row = paired[key]
        if labels != (row['source'], row['style'], row['street']):
            raise ValueError('Policy-dependent or mismatched cohort labels')
        policy = raw['policy']
        if policy in row['payoffs']:
            raise ValueError('Duplicate paired policy record')
        row['payoffs'][policy] = payoff
    rows = list(paired.values())
    if not rows:
        raise ValueError('No records')
    policies = set(rows[0]['payoffs'])
    if not {'A', 'B'} <= policies or any(set(r['payoffs']) != policies for r in rows):
        raise ValueError('Missing or inconsistent paired policy coverage')
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row['seed']].append(row)
    # Same evaluation cases and strata across training seeds are mandatory.
    designs = [set((r['cluster_id'], r['case_id'], r['seat'], r['source'], r['style'], r['street'])
                   for r in seed_rows) for seed_rows in by_seed.values()]
    if any(design != designs[0] for design in designs[1:]):
        raise ValueError('Evaluation cases differ across paired training seeds')
    seed_summaries = {str(seed): _comparisons(seed_rows, family_size=3)
                      for seed, seed_rows in by_seed.items()}
    pooled = _comparisons(rows)
    cohorts = {}
    cohort_tails = {}
    for dimension in ('source', 'style', 'street'):
        groups = defaultdict(list)
        for row in rows:
            groups[row[dimension]].append(row)
        cohorts[dimension] = {label: _comparisons(group) for label, group in groups.items()}
        cohort_tails[dimension] = {
            label: {p: tail_metrics([r['payoffs'][p] for r in group]) for p in sorted(policies)}
            for label, group in groups.items()}
    passing = sum(summary['B-A']['statistical_gate'] for summary in seed_summaries.values())
    return dict(pooled=pooled, per_seed=seed_summaries, seeds_passing=passing,
                per_seed_tail_metrics={str(seed):{p:tail_metrics([r['payoffs'][p] for r in group])
                    for p in sorted(policies)} for seed,group in by_seed.items()},
                statistical_gate=bool(len(by_seed) == 3 and passing >= 2 and pooled['B-A']['statistical_gate']),
                seed_count=len(by_seed), cohorts=cohorts, cohort_tail_metrics=cohort_tails,
                tail_metrics={p: tail_metrics([r['payoffs'][p] for r in rows]) for p in sorted(policies)},
                teacher_promotion_allowed=False,
                multiplicity='Primary pooled B-A: two-sided95%; seed B-A family: Bonferroni3; other comparisons/cohorts descriptive',
                street_interpretation='Whole-hand terminal payoff cohort; not a causal street effect',
                pooled_independence='Global deck cluster; shared training-seed evaluations averaged within cluster')


def plan_power(paired_cluster_values_bb100, *, available_clusters, true_delta=50,
               point_floor=25, target_power=.8, calibration_label='pilot',
               alpha=.05, family_size=3, seconds_per_cluster=None,
               remaining_budget_seconds=None, fixed_training_seconds=0):
    """Plan once from independent pilot/development cluster differences.

    Joint gate power is P(X >= max(point_floor, z*SE)), under a normal model.
    This is planning sensitivity, not a power guarantee under nonnormal tails.
    Conservative bounds permit arbitrary dependence between seed results.
    Planning all three seed gates is sufficient for both the >=2/3 condition
    and pooled primary: the SE of their sample mean cannot exceed their mean
    individual SE, while the pooled critical value is smaller. This avoids
    quietly omitting the pooled primary from the reported planning power.
    Cost is for the whole matched three-seed experiment per independent cluster;
    callers must include all sources/styles/seats/arms in measured throughput.
    Final data cannot be used to resize N or introduce early stopping.
    """
    if calibration_label not in ('pilot', 'development'):
        raise ValueError('Planning requires pilot/development data, never final evaluation')
    values = _numbers(paired_cluster_values_bb100)
    if len(values) < 2:
        raise ValueError('Need at least two independent pilot clusters to estimate variance')
    if not isinstance(available_clusters, int) or available_clusters < 0:
        raise ValueError('available_clusters must be a nonnegative integer')
    if not 0 < target_power < 1 or not all(isfinite(float(x)) for x in (true_delta, point_floor, fixed_training_seconds)):
        raise ValueError('Invalid power target or effect')
    if fixed_training_seconds < 0:
        raise ValueError('Negative training cost')
    z = _critical(alpha, family_size)
    sample_variance = variance(values)

    def power(n):
        if n < MIN_CLUSTERS:
            return 0.
        se = sqrt(sample_variance/n)
        if se == 0:
            return float(true_delta >= point_floor and true_delta > 0)
        threshold = max(point_floor, z*se)
        return 1-NORMAL.cdf((threshold-true_delta)/se)

    def needed(target):
        if true_delta < point_floor or (true_delta == point_floor and sample_variance > 0 and target > .5):
            return None
        upper = MIN_CLUSTERS
        while power(upper) < target and upper < 2**40:
            upper *= 2
        if power(upper) < target:
            return None
        lower = MIN_CLUSTERS
        while lower < upper:
            middle = (lower+upper)//2
            if power(middle) >= target:
                upper = middle
            else:
                lower = middle+1
        return lower

    feasible = available_clusters
    if seconds_per_cluster is not None:
        if not isfinite(seconds_per_cluster) or seconds_per_cluster <= 0:
            raise ValueError('Invalid measured seconds per complete matched cluster')
    if remaining_budget_seconds is not None:
        if not isfinite(remaining_budget_seconds) or remaining_budget_seconds < 0 or seconds_per_cluster is None:
            raise ValueError('Budget planning requires finite time and measured throughput')
        feasible = min(feasible, max(0, floor((remaining_budget_seconds-fixed_training_seconds)/seconds_per_cluster)))
    per_seed = power(feasible)
    conservative = max(0., (3*per_seed-1)/2)
    full_bound = max(0.,3*per_seed-2)
    needed_seed_condition = needed((1+2*target_power)/3)
    needed_joint = needed(1-(1-target_power)/3)
    return dict(calibration_label=calibration_label, calibration_clusters=len(values),
                sample_variance_bb100=sample_variance, standard_deviation_bb100=sqrt(sample_variance),
                available_clusters=available_clusters, feasible_clusters_per_seed=feasible,
                true_delta_bb100=true_delta, point_floor_bb100=point_floor,
                target_power=target_power, critical_z=z, family_size=family_size,
                power_per_seed=per_seed, power_at_least_two_of_three_conservative=conservative,
                power_full_return_gate_sufficient_bound=full_bound,
                power_at_least_two_of_three_if_independent=3*per_seed**2-2*per_seed**3,
                required_clusters_per_seed=needed_joint,
                required_clusters_for_two_of_three_only=needed_seed_condition,
                required_clusters_for_per_seed_target=needed(target_power),
                required_seconds=(fixed_training_seconds+needed_joint*seconds_per_cluster
                                  if needed_joint is not None and seconds_per_cluster is not None else None),
                status='adequate_planned_power' if full_bound >= target_power else 'inconclusive_insufficient_planned_power',
                model='Normal worst-seed pilot variance; all-three sufficient bound includes pooled primary; arbitrary cross-seed dependence',
                final_data_used_for_sample_size=False, early_stopping_allowed=False)
