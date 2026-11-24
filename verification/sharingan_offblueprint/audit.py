"""Verified-cache-only oracle: no imports or calls providing network access."""
from pathlib import Path
from verification.sharingan_real.actual_validation import PageReader
from verification.sharingan_real.reference import parse_header, decode_key


def classify(reference, available):
    if not available:
        return 'DATA_UNAVAILABLE'
    return {'ok':'FOUND','absent':'MISSING_KEY','action_count_mismatch':'ACTION_COUNT_MISMATCH'}.get(reference['status'],reference['status'].upper())


class CachedOracle:
    def __init__(self, root):
        self.root=Path(root)
        self.header=parse_header((self.root/'real-header.bin').read_bytes())
        self.reader=PageReader(self.root,self.header.file_len)
        self.reader.manifest[0]=dict(global_offset=0,length=4096,sha256=self.header.header_sha256)

    def query(self,row):
        try:
            ref=decode_key(self.header,row['key'],self.reader.read,expected_actions=len(row['actions']))
        except ValueError as error:
            if not str(error).startswith('unfetched page at '):
                raise
            return dict(status='DATA_UNAVAILABLE',detail=str(error),reference=None,ranges=[])
        pages={0}
        for span in ref['read_ranges']:
            if span['length']:
                pages.update(range(span['offset']//4096*4096,(span['offset']+span['length']+4095)//4096*4096,4096))
        intervals=[]
        for start in sorted(pages):
            size=self.reader.manifest[start]['length']
            self.reader.read(start,size)
            if intervals and intervals[-1][1]==start:intervals[-1][1]=start+size
            else:intervals.append([start,start+size])
        return dict(status=classify(ref,True),reference=ref,ranges=intervals)
