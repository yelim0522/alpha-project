import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from verify_cost_pilots import snapshot_bytes
from final_policy_experiment import publish_csv


class ExportTests(unittest.TestCase):
    def test_raw_and_legacy_encoded_snapshot(self):
        source='print("한글")\n'
        sha=hashlib.sha256(source.encode()).hexdigest()
        self.assertEqual(snapshot_bytes(source,sha),(source.encode(),False))
        self.assertEqual(snapshot_bytes(json.dumps(source),sha),(source.encode(),True))
        with self.assertRaises(ValueError):snapshot_bytes(json.dumps('different'),sha)

    def test_csv_raw_and_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'summary.csv'
            publish_csv(path,[dict(users=8,cpu=1.2)])
            self.assertEqual(path.read_text(),'users,cpu\n8,1.2\n')
            publish_csv(path,[dict(users=8,cpu=1.2)])
            with self.assertRaises(ValueError):publish_csv(path,[dict(users=8,cpu=2.)])


if __name__=='__main__':unittest.main()
