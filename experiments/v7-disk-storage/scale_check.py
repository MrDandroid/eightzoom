"""Independent read-only check of every touched address after the 100M disk replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sqlite3
import struct


def unpack(record):
    h = record[0]
    n, avg, width = h & 15, (h >> 4) & 1, h >> 5
    if not 1 <= n <= 8 or width not in (0, 1, 2):
        raise ValueError('invalid shape')
    return n, avg, struct.unpack('<'+('bhi'[width]) * (n*(1+avg)), record[1:])


def compare_value(source, actual, increments):
    n, avg, old = unpack(source)
    result_n, result_avg, got = unpack(actual)
    expected = (min(2147483647, old[0]+increments), *old[1:])
    if (result_n, result_avg, got) != (n, avg, expected):
        raise ValueError('action count, presence of average, or counter changed unexpectedly')
    return len(old)


def address(ordinal, shard, per_shard):
    rank = (ordinal*8191) % per_shard
    signed_upper = (2*(rank*(2**31)//per_shard) + 1 - shard%2) - 2**31
    unsigned_upper = signed_upper % (2**32)
    low = unsigned_upper ^ ((shard - 16 * (unsigned_upper % 5)) % 20)
    return signed_upper*(2**32) + low


def readonly(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro&immutable=1', uri=True)


def check(out, prior):
    replay=json.loads((out/'replay.json').read_text(encoding='utf-8'))
    build=json.loads((out/'build.json').read_text(encoding='utf-8'))
    reference=Path(build['input_directory'])
    per_shard=replay['rows']//20
    touched=[Counter() for _ in range(20)]
    phases=[json.loads(p.read_text(encoding='utf-8')) for p in prior]+[replay]
    for phase in phases:
        if phase['rows'] != replay['rows'] or phase['rng'] != replay['rng']:
            raise ValueError('incompatible initial table or replay input')
        for worker in range(phase['workers']):
            rng=random.Random(390551+worker)
            for _ in range(phase['per_worker_updates']):
                shard=rng.randrange(20)
                touched[shard][rng.randrange(per_shard)]+=1
    counts=dict(rows=0, touched_rows=0, updates=0, untouched_controls=0, counters_on_checked_rows=0)
    for shard, changes in enumerate(touched):
        counts['touched_rows']+=len(changes)
        counts['updates']+=sum(changes.values())
        rng=random.Random(927843+shard)
        controls=0
        while controls<1024:
            ordinal=rng.randrange(per_shard)
            if ordinal not in changes:
                changes[ordinal]=0
                controls+=1
        counts['untouched_controls']+=controls
        file=f'shard-{shard:02d}.sqlite'
        with readonly(reference/file) as original:
            template=[v for v, in original.execute('SELECT v FROM live ORDER BY k')]
        expected={address(i,shard,per_shard):(template[i%len(template)], delta) for i,delta in changes.items()}
        keys=sorted(expected)
        with readonly(out/'db'/file) as db:
            if db.execute('SELECT COUNT(*) FROM stage').fetchone()[0]:
                raise ValueError('unmerged rows after clean checkpoint')
            total=db.execute('SELECT COUNT(*) FROM live').fetchone()[0]
            if total != per_shard:
                raise ValueError('unexpected shard size')
            counts['rows']+=total
            for i in range(0,len(keys),250):
                block=keys[i:i+250]
                sql='SELECT k,v FROM live WHERE k IN ('+','.join('?' for _ in block)+')'
                for key,actual in db.execute(sql, block):
                    source,increments=expected.pop(key)
                    counts['counters_on_checked_rows']+=compare_value(source,actual,increments)
        if expected:
            raise ValueError('missing scale addresses')
    if counts['updates'] != sum(p['cache']['updates'] for p in phases) or counts['rows'] != replay['rows']:
        raise ValueError('replay update or row count mismatch')
    counts['phases']=len(phases)
    return counts


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    cli.add_argument('--prior-replay', action='append', type=Path, default=[])
    args=cli.parse_args()
    out=args.directory
    counts=check(out,args.prior_replay)
    with (out/'verification.json').open('x',encoding='utf-8') as file:
        json.dump(counts,file,indent=2)
    print(json.dumps(counts))
