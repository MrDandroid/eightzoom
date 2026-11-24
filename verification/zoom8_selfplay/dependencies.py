"""Verify pinned source dependencies or prepare them from a supplied pristine checkout.

Does not download anything, train, overwrite existing scratch copies, or touch models.
"""
import argparse
import hashlib
import json
from pathlib import Path

UPSTREAM=Path('experiments/generated/sharingan-runtime-v1/upstream')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='Pristine Poker Sharingan checkout at the pinned commit')
    args=parser.parse_args()
    ledger=json.loads(Path(__file__).with_suffix('.json').read_bytes())
    if not UPSTREAM.exists():
        from verification.sharingan_runtime import prepare
        if args.source is not None:prepare.SOURCE=args.source.resolve()
        if not prepare.SOURCE.is_dir():
            raise FileNotFoundError('Provide --source PATH for a pristine checkout at '+ledger['upstream_commit']+
                '; this tool never downloads models or source automatically.')
        prepare.main() # Independently verifies all422 original Git blob identities first.
    for row in ledger['files']:
        target=UPSTREAM/row['path']
        actual=hashlib.sha256(target.read_bytes()).hexdigest()
        if actual!=row['sha256']:raise ValueError('Pinned source mismatch: '+str(target))
    print(json.dumps(dict(pinned_commit=ledger['upstream_commit'],verified_source_files=len(ledger['files']),
        source=str(UPSTREAM),models_downloaded=False,training_started=False)))


if __name__=='__main__':main()
