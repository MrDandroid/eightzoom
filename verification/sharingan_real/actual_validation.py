"""Offline audit of saved real Range pages; never opens the hydrated sparse file."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct

from .reference import decode_key, parse_header, verify_native

MASK = (1 << 64)-1
VISIBLE_FIELDS = set('actions board bucket folded hand history hole id key ply pot public_history seat stacks street street_bets'.split())


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def infoset_key(history, bucket):
    z = history ^ (((bucket+1)*0x9e3779b97f4a7c15)&MASK)
    z = ((z^(z >> 30))*0xbf58476d1ce4e5b9)&MASK
    z = ((z^(z >> 27))*0x94d049bb133111eb)&MASK
    return (z^(z >> 31))|1


def preflop_class(hole):
    a,b = hole
    r1,r2 = sorted((a//4, b//4), reverse=True)
    if r1 == r2:
        return r1
    return (13 if a%4 == b%4 else 91)+r1*(r1-1)//2+r2


class PageReader:
    """Authenticate each needed standalone page before exposing any bytes."""
    def __init__(self, root, file_len):
        self.root, self.file_len = Path(root), file_len
        self.manifest = {}
        for line in (self.root/'page-provenance.jsonl').read_text().splitlines():
            row = json.loads(line)
            offset = row['global_offset']
            if offset in self.manifest and self.manifest[offset] != row:
                raise ValueError('conflicting page provenance')
            self.manifest[offset] = row
        self.used = {}
        self.cache = {}

    def read(self, offset, length):
        if offset < 0 or length < 0 or offset+length > self.file_len:
            raise ValueError('out of file range')
        result = bytearray()
        while length:
            base = offset//4096*4096
            row = self.manifest.get(base)
            if row is None:
                raise ValueError(f'unfetched page at {base}; no sparse-file fallback permitted')
            if base not in self.cache:
                data = (self.root/'real-pages'/f'{base}.bin').read_bytes()
                if len(data) != row['length'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                    raise ValueError(f'page hash/length mismatch at {base}')
                if row['length'] > 4096 or row['length'] <= 0:
                    raise ValueError('invalid page length')
                self.cache[base] = data
                self.used[base] = dict(row, path=str((self.root/'real-pages'/f'{base}.bin').resolve()))
            data = self.cache[base]
            take = min(length, len(data)-(offset-base))
            if take <= 0:
                raise ValueError('page does not cover needed bytes')
            result.extend(data[offset-base:offset-base+take])
            length -= take
            offset += take
        return bytes(result)


def load_audit_rows(root, mode):
    if mode not in ('query','drive'):
        raise ValueError('mode must be query or drive')
    root = Path(root)
    if mode == 'drive' and not (root/'drive-result.json').is_file():
        raise ValueError('drive-result.json completion marker is not present')
    native = [json.loads(x) for x in (root/f'{mode}-native.jsonl').read_text().splitlines()]
    previous = {r['id']:r['reference'] for r in map(json.loads, (root/f'{mode}-independent.jsonl').read_text().splitlines())}
    return native, previous


def verify_bucket_files(root):
    """Reuse earlier full-file hashing only while file size/mtime remain consistent."""
    old_path = root/'query-independent-audit.json'
    old = json.loads(old_path.read_text()) if old_path.is_file() else {}
    prior = {r['path']:r for r in old.get('bucket_files',[])}
    prior_time = datetime.fromisoformat(old['audited_utc']).timestamp() if old.get('success') else 0
    bucket_files = []
    for manifest in json.loads((root/'bucket-files.json').read_text()):
        path = Path(manifest['path'])
        stat = path.stat()
        if stat.st_size != manifest['bytes']:
            raise ValueError('real bucket file length mismatch')
        earlier = prior.get(manifest['path'], {})
        reusable = earlier.get('independently_rehashed') and earlier.get('sha256') == manifest['sha256'] and stat.st_mtime <= prior_time
        if not reusable and file_hash(path) != manifest['sha256']:
            raise ValueError('real bucket file SHA256 mismatch')
        bucket_files.append(dict(manifest, independently_rehashed=True,
            current_mtime_ns=stat.st_mtime_ns,
            hash_verification_source=str(old_path.resolve()) if reusable else 'fresh_stream_hash',
            reuse_condition='same size; modification time no later than prior full-file audit' if reusable else None))
    return bucket_files


def query_bucket_byte_evidence(root):
    path = root/'query-bucket-independent.json'
    if not path.is_file():
        return None
    evidence = json.loads(path.read_text())
    native = {r['id']:r for r in map(json.loads,(root/'query-bucket-audit.jsonl').read_text().splitlines()) if r.get('event') == 'bucket_audit'}
    files = {Path(r['path']).name:Path(r['path']) for r in json.loads((root/'bucket-files.json').read_text())}
    for row in evidence['checks']:
        canonical = native[row['id']]
        if canonical['index'] != row['index'] or row['offset'] != 2*row['index'] or canonical['native_bucket'] != row['bucket'] or not canonical['native_match']:
            raise ValueError('saved native canonical index differs from bucket-byte proof')
        with files[row['table']].open('rb') as table:
            table.seek(row['offset'])
            raw = table.read(2)
        if raw.hex() != row['raw_hex'] or int.from_bytes(raw,'little') != row['bucket']:
            raise ValueError('independent table bytes differ from query bucket proof')
    if len(evidence['checks']) != evidence['verified_records']:
        raise ValueError('query bucket proof record count differs')
    return {'source':str(path.resolve()), 'source_sha256':file_hash(path),
            'verified_records':len(evidence['checks']), 'native_canonical_index':True,
            'independent_u16_decode':True,
            'scope':'query contexts only; canonical indices remain native, table-byte decode independently rechecked'}


def audit(root, mode='query'):
    root = Path(root)
    native, previous = load_audit_rows(root, mode)
    h = parse_header((root/'real-header.bin').read_bytes())
    reader = PageReader(root, h.file_len)
    # Header was fetched separately, before the per-page provenance log began.
    if (root/'real-pages'/'0.bin').read_bytes() != (root/'real-header.bin').read_bytes():
        raise ValueError('header differs from fetched original page')
    header_response = json.loads((root/'header-response.json').read_text())
    if header_response['status'] != 206 or header_response['body_bytes'] != 4096 or not header_response['headers']['content-range'].startswith('bytes 0-4095/'):
        raise ValueError('header HTTP range provenance inconsistent')
    requests = [r for event in native if event.get('event') == 'requests' for r in event['requests']]
    outputs = {r['id']:r for r in native if r.get('event') == 'result'}
    if len(requests) != len(outputs) or len(previous) != len(outputs):
        raise ValueError('request/native/reference row count differs')
    summaries = [row for row in native if row.get('event') == 'summary']
    if len(summaries) != 1:
        raise ValueError('exactly one completed native summary required')
    summary = summaries[0]
    if mode == 'drive':
        saved_summary = json.loads((root/'drive-result.json').read_text())['summary']
        if saved_summary != summary or summary['decisions'] != len(outputs) or summary['aborted'] or summary['attempted'] != summary['completed']:
            raise ValueError('drive completion summary inconsistent with saved native outputs')
    audited = []
    counts = Counter()
    for request in requests:
        unexpected = set(request)-VISIBLE_FIELDS
        if unexpected:
            raise ValueError(f'nonvisible request fields: {sorted(unexpected)}')
        street = request['street']
        cards = request['hole']+request['board']
        if len(request['hole']) != 2 or len(request['board']) != (0,3,4,5)[street]:
            raise ValueError('hole/board count inconsistent with visible street')
        if any(not 0 <= card < 52 for card in cards) or len(set(cards)) != len(cards):
            raise ValueError('invalid/duplicate visible cards')
        if any(event['street'] > street for event in request['public_history']):
            raise ValueError('future street in public history')
        if infoset_key(request['history'], request['bucket']) != request['key']:
            raise ValueError('independent infoset key hash mismatch')
        if street == 0 and preflop_class(request['hole']) != request['bucket']:
            raise ValueError('independent preflop class mismatch')
        row = outputs[request['id']]
        for field,value in request.items():
            if row[field] != value:
                raise ValueError(f'native result changed context {field}')
        ref = decode_key(h, request['key'], reader.read, len(request['actions']))
        equality = verify_native(ref, row['index'], row.get('raw_q'))
        if ref != previous[request['id']]:
            raise ValueError('fresh byte audit differs from saved independent result')
        expected_status = 'found' if ref['status'] == 'ok' else 'missing' if ref['status'] == 'absent' else None
        if expected_status is None or row['status'] != expected_status:
            raise ValueError('invalid record or native status mismatch')
        proof = dict(ref, native_comparison=equality, id=request['id'], street=street)
        if expected_status == 'found':
            if not ref['valid_quantized_mass']:
                raise ValueError('real record does not sum to 255')
            bits = [struct.unpack('<I', struct.pack('<f', value))[0] for value in ref['compact_f32_weights']]
            if row['f32_bits'] != bits or row['probs'] != ref['compact_f32_weights']:
                raise ValueError('native Compact.probs float32 mismatch')
            if len(row['final_concrete_actions']) != len(row['final_normalized_action_probs']) or row['final_concrete_actions'] != request['actions']:
                raise ValueError('concrete action mapping differs; needs merge audit')
            if row['final_normalized_action_probs'] != ref['normalized_action_probs']:
                raise ValueError('native arena normalization mismatch')
            if not row['mismatch_rejected_unchanged']:
                raise ValueError('native wrong-action-count output was modified')
        else:
            if not row['missing_rejected_unchanged']:
                raise ValueError('native missing output was modified')
            directory = ref['directory']
            proof['absence_proof'] = {
                'method':'full fetched directory bucket; strictly sorted same-prefix keys; exact key absent',
                'key_count':directory['hi']-directory['lo'],
                'hydration_failure':False,
            }
        counts[f'street_{street}_{expected_status}'] += 1
        counts[expected_status] += 1
        audited.append(proof)
    bucket_files = verify_bucket_files(root)
    bucket_evidence = query_bucket_byte_evidence(root)
    return {
        'format':f'sharingan-real-{mode}-independent-audit-v1', 'mode':mode,
        'audited_utc':datetime.now(timezone.utc).isoformat(),
        'success':True, 'requests':len(requests), 'counts':dict(counts),
        'native_summary':summary,
        'input_sha256':{f'{mode}-native.jsonl':file_hash(root/f'{mode}-native.jsonl'),
                        f'{mode}-independent.jsonl':file_hash(root/f'{mode}-independent.jsonl')},
        'read_sparse_file':False, 'network_requests':0,
        'header_sha256':h.header_sha256, 'logical_file_bytes':h.file_len,
        'header_provenance':{'response':header_response, 'local_header_and_page_equal':True,
                             'sha256':h.header_sha256},
        'authenticated_pages_used':len(reader.used),
        'page_provenance':[reader.used[k] for k in sorted(reader.used)],
        'records':audited, 'bucket_files':bucket_files,
        'supplemental_query_bucket_byte_evidence':bucket_evidence,
        'bucket_verification':{
            'preflop':'independent 169-class arithmetic checked for every preflop request',
            'postflop':'real files have prior independent full-file SHA256 verification; native upstream BucketTables loader/indexer used; supplemental query proof independently checks 144 u16 table values at native canonical indices' if bucket_evidence else 'real files independently stream-rehashed; native upstream BucketTables loader/indexer used',
            'limit':'Suit-isomorphic indexing is native, not independently reproduced. Supplemental query row-byte verification does not imply all drive table rows independently checked.',
        },
        'visible_input_audit':{'unexpected_request_fields':[], 'opponent_holes_present':False,
                               'future_board_cards_present':False, 'board_lengths_checked':[0,3,4,5]},
        'limits':[
            'Range page hashes are verified against saved provenance; complete 169.9GB model part hashes were not recomputed.',
            'Native upstream Compact.find/entry is authoritative; this auditor independently verifies supplied bytes and outputs.',
            'Visible request shape and source slice verified; this does not independently replay poker legality or prove model quality.',
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='experiments/generated/sharingan-real-v1')
    parser.add_argument('--mode', choices=('query','drive'), default='query')
    parser.add_argument('--output', help='Optional new report path; drive cannot overwrite query audit')
    args = parser.parse_args()
    output = Path(args.output) if args.output else Path(args.root)/f'{args.mode}-independent-audit.json'
    if args.mode == 'drive' and output.resolve() == (Path(args.root)/'query-independent-audit.json').resolve():
        parser.error('drive output cannot overwrite query-independent-audit.json')
    result = audit(args.root, args.mode)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'output':str(output.resolve()), 'success':result['success'],
                      'counts':result['counts'], 'pages':result['authenticated_pages_used']}))


if __name__ == '__main__':
    main()
