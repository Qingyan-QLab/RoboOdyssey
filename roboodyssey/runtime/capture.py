"""Optional original sensor storage, linked to the exact sampled actual state."""
from pathlib import Path
import json

import numpy as np

from ..artifacts.layout import json_digest, sha256_file, write_json, safe_id
from ..contracts.snapshots import state_version


class OrderedWriter:
    """One writer, at most two outstanding frames. Drain even on interruption."""
    def __init__(self, archive):
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frame-archive')
        self.pending = deque()
        self.archive = archive
        if type(archive) is ObservationArchive:
            self.archive = ObservationArchive(archive.root)
            self.archive.compact = True

    def submit(self, observation, context):
        from copy import deepcopy
        if len(self.pending) == 2:
            self.pending.popleft().result()
        # The context factory owns the state copy, sensor buffers can be reused.
        frozen = deepcopy(observation)
        self.pending.append(self.pool.submit(self.archive.save, frozen, **context))

    def close(self):
        try:
            while self.pending:
                self.pending.popleft().result()
        finally:
            self.pool.shutdown(wait=True)


class ObservationArchive:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, observation, *, scene_id, session_id, task_id, state, camera_pose=None):
        timing = observation['timing']
        frame_id = timing['frame_id']
        directory = self.root/safe_id(session_id)/f'{frame_id:09d}'
        directory.mkdir(parents=True, exist_ok=False)
        images = {}
        for name, value in observation.get('images', {}).items():
            if value is None:
                continue
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise ValueError('sensor arrays cannot contain Python objects')
            file = directory/(safe_id(str(name))+'.npy')
            np.save(file, array, allow_pickle=False)
            images[str(name)] = {'file': file.relative_to(self.root.parent).as_posix(),
                                'sha256': sha256_file(file), 'shape': list(array.shape), 'dtype': str(array.dtype)}
        depth = None
        if observation.get('depth') is not None:
            array = np.asarray(observation['depth'])
            if array.dtype.hasobject:
                raise ValueError('depth cannot contain Python objects')
            file = directory/'depth.npy'
            np.save(file, array, allow_pickle=False)
            depth = {'file': file.relative_to(self.root.parent).as_posix(), 'sha256': sha256_file(file),
                     'shape': list(array.shape), 'dtype': str(array.dtype)}
        import hashlib
        compact = getattr(self, 'compact', False)
        canonical = json.dumps(state, ensure_ascii=False, sort_keys=True,
                               separators=(',', ':'), allow_nan=False).encode('utf-8')
        version = hashlib.sha256(b'{"source":"actual","state":' + canonical + b'}').hexdigest()
        state_file = self.root/'states'/(version+'.json')
        if not compact and not state_file.exists():
            write_json(state_file, state)
        elif not state_file.exists():
            state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_file.with_suffix('.json.tmp')
            tmp.write_bytes(canonical + bytes([10]))
            tmp.replace(state_file)
        record = {'schema_version': 1, 'scene_id': scene_id, 'session_id': session_id,
                  'task_id': task_id, 'frame_id': frame_id, 'timing': dict(timing),
                  'state_source': 'actual', 'state_version': version,
                  'state_content_sha256': hashlib.sha256(canonical).hexdigest(),
                  'state_file': state_file.relative_to(self.root.parent).as_posix(),
                  'state_sha256': sha256_file(state_file), 'camera_pose': camera_pose,
                  'pose': observation.get('pose'), 'images': images, 'depth': depth,
                  'media_status': 'ready' if images else 'missing_rgb'}
        with (self.root/'frames.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
        return record
