"""Read-only, standard-library scoring of paired Teacher bridge JSONL.

Usage: python -m verification.zoom8_selfplay.score_teacher OUT.json INPUT.jsonl [...]
Inputs/models are never modified. SQLite temporary storage bounds RAM independently
of deal count. All interval observations are complete deck clusters, not seats/fields.
"""
import argparse
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Moments:
    def __init__(self):
        self.n = 0
        self.mean = self.m2 = 0.0

    def add(self, value):
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def result(self):
        se = math.sqrt(max(0.0, self.m2) / (self.n - 1) / self.n) if self.n > 1 else None
        half = critical95(self.n - 1) * se if se is not None else None
        return {"net_bb100": self.mean * 100 if self.n else None,
                "ci95": [(self.mean - half) * 100, (self.mean + half) * 100] if half is not None else None,
                "se_bb100": se * 100 if se is not None else None,
                "independent_deal_clusters": self.n}


def critical95(df):
    # Tabulated t(.975), then Cornish-Fisher expansion (error < 2e-5 at df>30).
    values = [12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
              2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
              2.200985, 2.178813, 2.160369, 2.144787, 2.131450,
              2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
              2.079614, 2.073873, 2.068658, 2.063899, 2.059539,
              2.055529, 2.051831, 2.048407, 2.045230, 2.042272]
    if df < 1:
        return float("nan")
    if df <= 30:
        return values[df - 1]
    z = 1.959963984540054
    return z + (z**3 + z)/(4*df) + (5*z**5 + 16*z**3 + 3*z)/(96*df**2) + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*df**3)


def add_counts(total, delta):
    for key, value in delta.items():
        if isinstance(value, list):
            require(len(value) == 4, f"bad diagnostic street vector: {key}")
            prior = total.setdefault(key, [0]*4)
            for i, number in enumerate(value):
                require(type(number) is int and number >= 0, "invalid diagnostic count")
                prior[i] += number
        else:
            require(type(value) is int and value >= 0, "invalid diagnostic scalar")
            total[key] = total.get(key, 0) + value


def number_vector(value, size, label, nonnegative=False):
    require(isinstance(value, list) and len(value) == size, f"bad {label} length")
    require(all(type(x) is int and (not nonnegative or x >= 0) for x in value), f"invalid {label}")


def verify_covariances(db, arms, field_summaries, pooled_summary, fields):
    """Independently recompute reported cross-arm covariance, retaining one deck."""
    means = [[0.0]*len(arms) for _ in range(4)]
    cross = [[[0.0]*len(arms) for _ in arms] for _ in range(4)]
    count = 0
    index = {arm:i for i,arm in enumerate(arms)}
    cursor = db.execute("SELECT cluster,arm,field,payload FROM rows ORDER BY cluster,arm,field")
    for _,group in itertools.groupby(cursor,key=lambda row:row[0]):
        vectors = [[0.0]*len(arms) for _ in range(4)]
        for _,arm,field,payload in group:
            if arm in index:
                vectors[field][index[arm]] = sum(json.loads(payload)[0])/1600
        vectors[3] = [sum(vectors[f][a] for f in range(3))/3 for a in range(len(arms))]
        count += 1
        for f,vector in enumerate(vectors):
            delta = [x-y for x,y in zip(vector,means[f])]
            for a in range(len(arms)):
                means[f][a] += delta[a]/count
            for a in range(len(arms)):
                for b in range(len(arms)):
                    cross[f][a][b] += delta[a]*(vector[b]-means[f][b])
    for f,summary in enumerate([field_summaries[name] for name in fields]+[pooled_summary]):
        if "cluster_covariance_bb2" not in summary:
            continue
        supplied = summary["cluster_covariance_bb2"]
        require(len(supplied) == len(arms) and all(len(v)==len(arms) for v in supplied), "bad covariance shape")
        for a in range(len(arms)):
            for b in range(len(arms)):
                expected = cross[f][a][b]/(count-1) if count > 1 else 0
                require(math.isclose(supplied[a][b],expected,rel_tol=1e-8,abs_tol=1e-7), "summary covariance mismatch")


def ingest(db, paths):
    db.executescript("""
        CREATE TABLE rows(arm TEXT, cluster INTEGER, field INTEGER, payload TEXT,
                          PRIMARY KEY(arm,cluster,field));
        CREATE TABLE hands(arm TEXT, cluster INTEGER, field INTEGER, seat INTEGER,
                           ticks INTEGER, mask INTEGER);
        CREATE TABLE decks(cluster INTEGER PRIMARY KEY, seed TEXT);
        CREATE TABLE file_seen(cluster INTEGER, field INTEGER, PRIMARY KEY(cluster,field));
    """)
    reference = None
    arm_hashes = {}
    sources = []
    duplicates = 0
    for path in paths:
        protocol = None
        db.execute("DELETE FROM file_seen")
        counters = collections.Counter()
        diag = collections.defaultdict(dict)
        summaries = {}
        field_summaries = {}
        field_moments = collections.defaultdict(Moments)
        pooled_summary = complete = None
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                r = json.loads(raw)
                kind = r["type"]
                if kind == "protocol":
                    require(protocol is None and line_number == 1, "one leading protocol required")
                    protocol = r
                    require(r["version"] == "zoom8-mccfr-teacher-paired-v1", "unsupported protocol")
                    require(r["hero_rotations"] == 8 and r["original_bb_ticks"] == 200, "wrong game units")
                    require(len(r["fields"]) == 3 and len(set(r["fields"])) == 3, "three distinct fields required")
                    require(len(r["arms"]) == len(set(r["arms"])), "duplicate arm labels")
                    require({"teacher", "uniform", "fold_free_check"} <= set(r["arms"]), "baseline arms required")
                    comparable = {k:v for k,v in r.items() if k not in ("arms", "models")}
                    if reference is None:
                        reference = comparable
                    else:
                        require(comparable == reference, f"protocol mismatch: {path}")
                    models = {m["path"]:m["sha256"] for m in r["models"]}
                    require(set(models) == set(r["arms"]) - {"teacher", "uniform", "fold_free_check"}, "model ledger/arms mismatch")
                    for arm, sha in models.items():
                        require(arm not in arm_hashes or arm_hashes[arm] == sha, "same model path has different hash")
                        arm_hashes[arm] = sha
                    continue
                require(protocol is not None, "record before protocol")
                if kind == "cluster":
                    cluster, field = r["cluster"], r["field_id"]
                    require(type(cluster) is int and cluster >= 0 and type(field) is int and 0 <= field < 3, "invalid cluster/field")
                    require(r["field"] == protocol["fields"][field], "field label mismatch")
                    try:
                        db.execute("INSERT INTO file_seen VALUES (?,?)",(cluster,field))
                    except sqlite3.IntegrityError:
                        raise ValueError("duplicate cluster within input") from None
                    for key in ("illegal_count", "conservation_failures", "state_parity_failures"):
                        require(type(r[key]) is int and r[key] >= 0, f"invalid {key}")
                        counters[key] += r[key]
                    old = db.execute("SELECT seed FROM decks WHERE cluster=?", (cluster,)).fetchone()
                    require(old is None or old[0] == str(r["deck_seed"]), "full-deck seed mismatch")
                    db.execute("INSERT OR IGNORE INTO decks VALUES (?,?)", (cluster,str(r["deck_seed"])))
                    keys = ["returns_ticks_by_arm", "rake_ticks_by_arm", "hero_reached_street_mask_by_arm", "decisions_per_hand_by_arm", "diagnostic_delta_by_arm", "cluster_mean_bb_by_arm"]
                    require(all(len(r[key]) == len(protocol["arms"]) for key in keys), "arm array length mismatch")
                    for a, arm in enumerate(protocol["arms"]):
                        ticks, rake, masks, decisions, delta = (r[key][a] for key in keys[:5])
                        for vec, label, positive in ((ticks,"returns",False),(rake,"rake",True),(masks,"reach masks",True),(decisions,"decisions",True)):
                            number_vector(vec, 8, label, positive)
                        require(all(0 <= mask < 16 for mask in masks), "invalid street decision mask")
                        mean = sum(ticks)/1600
                        require(math.isclose(mean,r["cluster_mean_bb_by_arm"][a],abs_tol=1e-10), "cluster summary disagrees with returns")
                        field_moments[(field,arm)].add(mean)
                        add_counts(diag[arm],delta)
                        payload = canonical([ticks,rake,masks,decisions,delta])
                        old = db.execute("SELECT payload FROM rows WHERE arm=? AND cluster=? AND field=?",(arm,cluster,field)).fetchone()
                        if old:
                            require(old[0] == payload, f"duplicate arm cluster differs: {arm}/{cluster}/{field}")
                            duplicates += 1
                        else:
                            db.execute("INSERT INTO rows VALUES (?,?,?,?)",(arm,cluster,field,payload))
                            db.executemany("INSERT INTO hands VALUES (?,?,?,?,?,?)",[(arm,cluster,field,s,ticks[s],masks[s]) for s in range(8)])
                elif kind == "arm_summary":
                    require(r["arm"] not in summaries, "duplicate arm summary")
                    summaries[r["arm"]] = r["diagnostics"]
                elif kind == "field_summary":
                    require(r["field"] not in field_summaries, "duplicate field summary")
                    field_summaries[r["field"]] = r
                elif kind == "pooled_summary":
                    require(pooled_summary is None, "duplicate pooled summary")
                    pooled_summary = r
                elif kind == "complete":
                    require(complete is None, "duplicate complete record")
                    complete = r
                elif kind == "source_query":
                    pass  # This scorer never opens raw models; provenance is a separate audit.
                else:
                    raise ValueError(f"unsupported record type: {kind}")
        require(complete is not None and pooled_summary is not None, "missing completion/pooled summary")
        n = protocol["clusters_per_field"]
        require(n > 0 and not complete["deadline_reached"], "partial/deadline run cannot be merged as complete")
        count,minimum,maximum = db.execute("SELECT count(*),min(cluster),max(cluster) FROM file_seen").fetchone()
        require(count == n*3 and minimum == 0 and maximum == n-1, "incomplete common clusters")
        require(complete["complete_clusters_by_field"] == [n]*3 and complete["planned_clusters_per_field"] == n, "complete count mismatch")
        require(set(summaries) == set(protocol["arms"]), "missing arm summaries")
        for arm in summaries:
            require(summaries[arm]["counts"] == diag[arm], f"diagnostic summary mismatch: {arm}")
        for key in ("illegal_count", "conservation_failures", "state_parity_failures"):
            require(complete[key] == counters[key], f"complete {key} mismatch")
        require(set(field_summaries) == set(protocol["fields"]), "missing field summaries")
        for field,name in enumerate(protocol["fields"]):
            summary = field_summaries[name]
            require(summary["complete_clusters"] == n, "field summary count mismatch")
            for a,arm in enumerate(protocol["arms"]):
                require(math.isclose(summary["cluster_mean_bb_sum_by_arm"][a],field_moments[(field,arm)].mean*n,abs_tol=1e-8), "field summary sum mismatch")
        require(pooled_summary["complete_joint_clusters"] == n, "pooled summary count mismatch")
        for a,arm in enumerate(protocol["arms"]):
            expected = sum(field_moments[(f,arm)].mean*n for f in range(3))/3
            require(math.isclose(pooled_summary["cluster_mean_bb_sum_by_arm"][a],expected,abs_tol=1e-8), "pooled summary sum mismatch")
        verify_covariances(db,protocol["arms"],field_summaries,pooled_summary,protocol["fields"])
        sources.append({"path":str(path),"sha256":digest.hexdigest(),"complete":complete,"arm_summaries":summaries})
        db.commit()
    db.execute("CREATE INDEX hand_tail ON hands(arm,ticks)")
    return reference, arm_hashes, sources, duplicates


def tail_report(db, arm):
    n = db.execute("SELECT count(*) FROM hands WHERE arm=?",(arm,)).fetchone()[0]
    rank = lambda p: min(n-1,max(0,math.ceil(n*p)-1))
    quantile = lambda p: db.execute("SELECT ticks FROM hands WHERE arm=? ORDER BY ticks LIMIT 1 OFFSET ?",(arm,rank(p))).fetchone()[0]/200
    mass = n * 0.10
    whole = int(mass)
    lower = db.execute("SELECT sum(ticks) FROM (SELECT ticks FROM hands WHERE arm=? ORDER BY ticks LIMIT ?)",(arm,whole)).fetchone()[0] or 0
    next_value = db.execute("SELECT ticks FROM hands WHERE arm=? ORDER BY ticks LIMIT 1 OFFSET ?",(arm,whole)).fetchone()[0]
    loss50, loss100 = db.execute("SELECT sum(ticks<=-10000),sum(ticks<=-20000) FROM hands WHERE arm=?",(arm,)).fetchone()
    return {"hands":n,"min_bb":quantile(0),"p01_bb":quantile(.01),"p05_bb":quantile(.05),"median_bb":quantile(.5),
            "p95_bb":quantile(.95),"p99_bb":quantile(.99),"max_bb":quantile(1),
            "lower10_cvar_bb":(lower+(mass-whole)*next_value)/mass/200,
            "loss_at_least_50bb_rate":loss50/n,"loss_at_least_100bb_rate":loss100/n}


def condition_report(db, arm, field=None):
    where = "arm=?" + (" AND field=?" if field is not None else "")
    params = (arm,) if field is None else (arm,field)
    total = db.execute(f"SELECT count(*) FROM hands WHERE {where}",params).fetchone()[0]
    result = {}
    for street,bit in zip(("preflop","flop","turn","river"),(1,2,4,8)):
        count,amount = db.execute(f"SELECT count(*),sum(ticks) FROM hands WHERE {where} AND (mask & ?) != 0",params+(bit,)).fetchone()
        result[street] = {"hands":count,"reach_rate":count/total,
                          "conditional_net_bb100":amount/count/2 if count else None}
    return result


def score(paths):
    start = time.monotonic()
    require(paths, "at least one input required")
    with tempfile.TemporaryDirectory(prefix="zoom8-score-") as directory:
        db = sqlite3.connect(str(Path(directory)/"scores.sqlite"))
        try:
            db.execute("PRAGMA cache_size=-8192")
            db.execute("PRAGMA temp_store=FILE")
            protocol,hashes,sources,duplicates = ingest(db,paths)
            arms = [r[0] for r in db.execute("SELECT DISTINCT arm FROM rows ORDER BY arm")]
            n = protocol["clusters_per_field"]
            policies = collections.defaultdict(Moments)
            comparisons = collections.defaultdict(Moments)
            rake_totals = collections.Counter()
            # One common deck in memory at a time, including all fields and arms.
            cursor = db.execute("SELECT cluster,arm,field,payload FROM rows ORDER BY cluster,arm,field")
            for cluster, group in itertools.groupby(cursor,key=lambda r:r[0]):
                values = collections.defaultdict(dict)
                for _,arm,field,payload in group:
                    decoded = json.loads(payload)
                    values[arm][field] = decoded[0]
                    rake_totals[arm] += sum(decoded[1])
                require(set(values) == set(arms) and all(set(v) == {0,1,2} for v in values.values()), "arms do not share all complete decks")
                scopes = {}
                for arm in arms:
                    v = values[arm]
                    measures = {"overall":sum(sum(v[f]) for f in range(3))/4800}
                    measures.update({f"source:{f}":sum(v[f])/1600 for f in range(3)})
                    measures.update({f"seat:{s}":sum(v[f][s] for f in range(3))/600 for s in range(8)})
                    scopes[arm] = measures
                    for scope,value in measures.items():
                        policies[(arm,scope)].add(value)
                for left,right in itertools.combinations(arms,2):
                    for scope in scopes[left]:
                        comparisons[(left,right,scope)].add(scopes[left][scope]-scopes[right][scope])
            def grouped(results, key):
                return {"overall":results[key+("overall",)].result(),
                        "by_source":{name:results[key+(f"source:{f}",)].result() for f,name in enumerate(protocol["fields"])},
                        "by_position":[dict(seat=s,position=["SB","BB","UTG_straddle","UTG+1","LJ","HJ","CO","BTN"][s],
                            **results[key+(f"seat:{s}",)].result()) for s in range(8)]}
            policy_results = {}
            for arm in arms:
                require(policies[(arm,"overall")].n == n, "joint cluster count mismatch")
                policy_results[arm] = dict(grouped(policies,(arm,)),tails=tail_report(db,arm),
                    total_rake_ticks=rake_totals[arm],
                    conditional_street_reach={"mask_semantics":"Hero had at least one decision on the street; not physical board reach",
                        "causal_interpretation":False,"overall":condition_report(db,arm),
                        "by_source":{name:condition_report(db,arm,f) for f,name in enumerate(protocol["fields"])}})
            result = {"format":"zoom8-teacher-score-v1","protocol":protocol,"model_hashes":hashes,
                "sources":sources,"duplicate_arm_cluster_rows_verified":duplicates,
                "independent_deal_clusters":n,"hands_per_arm":n*24,
                "policies":policy_results,
                "paired_comparisons":[dict(left=left,right=right,**grouped(comparisons,(left,right))) for left,right in itertools.combinations(arms,2)],
                "limitations":["Nominal two-sided Student-t 95% intervals on complete deck means; no multiplicity correction or sequential-stopping correction; tiny samples and heavy tails can impair coverage.",
                    "Three fields and eight hero rotations share a deck; only deck clusters are independent observations.",
                    "The bridge reach mask records streets with a Hero decision, not all physically reached streets (all-ins and no-action wins may be omitted). These arm-dependent selections are descriptive, not causal street contributions; tails are descriptive hand marginals.",
                    "Synthetic opponents are uncalibrated; no claim of strength against humans or universal off-menu robustness.",
                    "Legality, conservation and state parity counts are checked for report consistency, not recomputed from hand histories; full payoff vectors/decks are absent.",
                    "Deck identity is checked via protocol/cluster seeds; exact deck cards are not present. Model and bucket hashes are compared as recorded, files are not loaded.",
                    "Source-query provenance and average/current classification require a separate raw-checkpoint audit; latency percentiles are reported per input and cannot be pooled from summaries."],
                "scoring_seconds":time.monotonic()-start}
            result["integrity"] = {key:sum(s["complete"][key] for s in sources) for key in ("illegal_count","conservation_failures","state_parity_failures")}
            result["integrity"]["scope"] = "execution counts across input runs, including duplicate baseline executions"
            result["timing"] = {"input_elapsed_seconds_sum":sum(s["complete"]["elapsed_seconds"] for s in sources),
                                 "scoring_seconds":result["scoring_seconds"]}
            return result
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("inputs",nargs="+")
    args = parser.parse_args()
    result = score(args.inputs)
    with Path(args.output).open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output":args.output,"independent_deal_clusters":result["independent_deal_clusters"],
                      "integrity":result["integrity"],"policies":{a:r["overall"] for a,r in result["policies"].items()}}))


if __name__ == "__main__":
    main()
