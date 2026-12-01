import json
from pathlib import Path
import sys
import tempfile
import unittest

import resume_coordination_diagnosis as resume


class ResumeTests(unittest.TestCase):
    def test_existing_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            resume.publish_if_identical(path, {'runs': 72})
            before = path.read_bytes()
            resume.publish_if_identical(path, {'runs': 72})
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                resume.publish_if_identical(path, {'runs': 20})
            self.assertEqual(path.read_bytes(), before)

    def test_inspect_validates_saved_identity_and_preserves_bytes(self):
        exp = resume.exp
        manifest = dict(tasks=exp.tasks(), python=sys.version, source_sha256={})
        identity = exp.digest(manifest)
        task = manifest['tasks'][0]
        row = dict(task=task, config=vars(exp.config(task)), manifest_sha256=identity,
                   trace_sha256='same-input', summary=dict(memory_violations=0,
                   memory_after_cleanup_reserved_mb=0), diagnostics=dict(
                       max_gpu_excess=0, max_link_excess=0, wait_error=0, traffic_error=0))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/identity
            exp.publish(directory/'manifest.json', json.dumps(manifest))
            path = directory/'runs'/(exp.name(task)+'.json')
            exp.publish(path, json.dumps(row))
            before = path.read_bytes()
            _, rows, hashes = resume.inspect(directory)
            self.assertEqual(len(rows), 1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(hashes[str(path.relative_to(directory))], resume.sha(path))


if __name__ == '__main__':
    unittest.main()
