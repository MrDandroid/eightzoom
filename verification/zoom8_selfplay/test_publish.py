"""Small archive byte-roundtrip checks only, no campaign/model access."""
import random
from pathlib import Path
import tempfile
import unittest

from .publish import create, pack_jsonl, unpack_digest, zip_sources


class PublishTests(unittest.TestCase):
    def test_deterministic_gzip_shards_and_stream_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"tiny.jsonl"
            source.write_bytes(random.Random(13).randbytes(16000))
            first = pack_jsonl(source,root/"a",limit=1024)
            second = pack_jsonl(source,root/"b",limit=1024)
            a = [root/"a"/name for name in first["parts"]]
            b = [root/"b"/name for name in second["parts"]]
            self.assertGreater(len(a),1)
            self.assertEqual([p.read_bytes() for p in a],[p.read_bytes() for p in b])
            self.assertTrue(all(p.stat().st_size <= 1024 for p in a))
            self.assertEqual(unpack_digest(a),(first["source_sha256"],16000))
            damaged = bytearray(a[0].read_bytes())
            damaged[0] = 0
            a[0].write_bytes(damaged)
            with self.assertRaises(OSError):
                unpack_digest(a)

    def test_zip_verifies_each_original_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"log.txt"
            source.write_bytes(b"finished\n"*10)
            result = zip_sources([(source,"log.txt")],root/"logs.zip")
            self.assertTrue(result["roundtrip_verified"])
            self.assertEqual(result["members"][0]["source_bytes"],90)

    def test_existing_destination_rejected_before_campaign_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,"refusing to overwrite"):
                create(Path("missing-root"),Path(directory),Path("missing-workspace"))


if __name__ == "__main__":
    unittest.main()
