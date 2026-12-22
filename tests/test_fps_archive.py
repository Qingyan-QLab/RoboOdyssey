from pathlib import Path
import tempfile, json, hashlib, unittest
import numpy as np
from roboodyssey.runtime.capture import OrderedWriter, ObservationArchive
from roboodyssey.contracts.snapshots import state_version
from roboodyssey.artifacts.layout import json_digest


class ArchiveTests(unittest.TestCase):
    def test_order_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'observations'
            archive = ObservationArchive(root)
            writer = OrderedWriter(archive)
            state = {'objects':{'橱柜':{'position':[1.,2.,3.]}}, 'label':True}
            image = np.zeros((256,256,3),dtype=np.uint8)
            for i in range(12):
                image.fill(i)
                writer.submit(dict(timing=dict(frame_id=i),images=dict(front=image)),
                              dict(scene_id='scene',session_id='session',task_id='task',state=state))
                self.assertLessEqual(len(writer.pending), 2)
            writer.close()
            data = list(map(json.loads,(root/'frames.jsonl').read_text().splitlines()))
            self.assertEqual([r['frame_id'] for r in data], list(range(12)))
            for i,r in enumerate(data):
                self.assertEqual(r['state_version'], state_version(state,source='actual'))
                self.assertEqual(r['state_content_sha256'],json_digest(state,allow_nan=False))
                self.assertTrue((np.load(root.parent/r['images']['front']['file']) == i).all())
                self.assertEqual(hashlib.sha256((root.parent/r['state_file']).read_bytes()).hexdigest(),r['state_sha256'])

    def test_failure(self):
        class Broken:
            def save(self, obs):
                raise OSError('disk full')
        writer = OrderedWriter(Broken())
        writer.submit({}, {})
        with self.assertRaisesRegex(OSError,'disk full'):
            writer.close()
