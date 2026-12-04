"""Reproduce the isolated genuine missing/empty-row engineering probe. No blind data read."""
import json
import subprocess
from pathlib import Path
from run import HERE, OUTPUT, DEPS, MODELS, SEEDS, digest

if __name__ == '__main__':
    exe = OUTPUT / 'support-probe.exe'
    OUTPUT.mkdir(exist_ok=True, parents=True)
    cmd = ['rustc','--edition=2021','-C','opt-level=3','-C','link-arg=/Brepro',HERE/'support_probe.rs',
           '-o',exe,'-L',f'dependency={DEPS / "deps"}']
    for name in ('zoom8_mccfr','serde','serde_json'):
        lib, = (DEPS/'deps').glob(f'lib{name}-*.rlib')
        cmd.extend(['--extern',f'{name}={lib}'])
    for native in (DEPS/'build').glob('*/out'):
        cmd.extend(['-L',f'native={native}'])
    subprocess.run(cmd, check=True)
    metadata=[MODELS/f'late-{seed}.json' for seed in SEEDS]
    for path in metadata:
        meta=json.loads(path.read_bytes())
        assert digest(Path(meta['file']))==meta['sha256']
    result=json.loads(subprocess.check_output([exe,*metadata]))
    result['source_sha256']=digest(HERE/'support_probe.rs')
    result['frozen_search_sha256']=digest(HERE/'river_search.rs')
    (HERE/'support_probe.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for row in result['runs']:
        print(row['seed'],row['eligible_states'],row['observed_hole_counts_hit_empty_missing'],
              row['global_all_streets_stored_positive_empty'],[w['type'] for w in row['witnesses']])
