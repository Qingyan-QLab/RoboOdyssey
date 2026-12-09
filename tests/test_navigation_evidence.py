"""Scene revision round trips retain independently verifiable collision evidence."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from roboodyssey.artifacts.layout import sha256_file
from roboodyssey.contracts.doors import profile_digest
from roboodyssey.contracts.navigation_io import read_navigation_npz, write_navigation_npz
from roboodyssey.scenes.navigation_evidence import verify_navigation_evidence


class NavigationEvidenceTests(unittest.TestCase):
    def test_roundtrip_and_scene_robot_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset, metadata = root/'scene.usdz', root/'metadata.json'
            asset.write_bytes(b'scene')
            metadata.write_text('{}')
            setup = {'inputs': {'scene_usdz_sha256': sha256_file(asset),
                                'scene_metainfo_sha256': sha256_file(metadata)}}
            evidence = dict(inputs=dict(setup['inputs'], environment_setup_sha256=profile_digest(setup)),
                            scene_id='scene', origin_xy=[0., 0.], height=2, width=2,
                            resolution=.1, robot_radius_m=.1, robot_height_m=1.5,
                            object_cells={'cabinet': {'static': [[1, 1]], 'dynamic': []}}, static_cells=[])
            source = json.dumps(evidence)
            nav = dict(scene_id='scene', resolution=.1, origin_xy=[0., 0.], floor_height=0.,
                       robot_radius=.1, connectivity=8, static_occupancy=[[0, 0], [0, 1]],
                       static_base_occupancy=[[0, 0], [0, 1]], dynamic_occupancy=[[0, 0], [0, 0]],
                       room_labels=[[1, 1], [1, 1]], room_ids=['room'], environment_setup=setup,
                       physx_occupancy_json=source)
            path = root/'navigation.npz'
            write_navigation_npz(path, nav)
            reread = read_navigation_npz(path)
            self.assertEqual(reread['physx_occupancy_json'], source)
            write_navigation_npz(path, reread)
            with np.load(path, allow_pickle=False) as archive:
                loaded = {key: archive[key].copy() for key in archive.files}
            dataset = SimpleNamespace(scene_asset=lambda _: asset, scene_metadata_path=lambda _: metadata,
                                      scene_build=lambda _: {'environment_setup': setup})
            config = SimpleNamespace(robot_radius=.1, camera_height=1.5)
            verify_navigation_evidence(loaded, dataset, 'scene', config)
            self.assertEqual(loaded['verified_physx_occupancy'], evidence)
            config.robot_radius = .2
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                verify_navigation_evidence(loaded, dataset, 'scene', config)
            self.assertNotIn('verified_physx_occupancy', loaded)
            config.robot_radius = .1
            metadata.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                verify_navigation_evidence(loaded, dataset, 'scene', config)

    def test_reprofile_preserves_geometry_and_requires_unexpanded_sampling(self):
        from roboodyssey.contracts.navigation_io import reprofile_cell_navigation
        from roboodyssey.scenes.robot_body import resolve_robot
        profile = resolve_robot('stretch3').identity()
        evidence = {'sampling': 'full_cell_overlap_and_center_floor_support_v3_coplanar_kinematic_initial',
                    'robot_height_m': profile['camera_height_m'], 'robot_radius_m': .1}
        raw = np.zeros((20, 20), dtype=int)
        raw[10, 10] = 1
        nav = {'physx_occupancy_json': json.dumps(evidence), 'static_base_occupancy': raw.tolist(),
               'origin_xy': [0, 0], 'resolution': .1}
        converted = reprofile_cell_navigation(nav, profile)
        self.assertEqual(converted['physx_occupancy_json'], nav['physx_occupancy_json'])
        self.assertEqual(converted['static_base_occupancy'], nav['static_base_occupancy'])
        self.assertEqual(converted['robot_radius'], profile['robot_radius_m'])
        self.assertGreater(np.asarray(converted['static_occupancy']).sum(), raw.sum())
        evidence['sampling'] = 'radius_inflated'
        nav['physx_occupancy_json'] = json.dumps(evidence)
        with self.assertRaises(ValueError):
            reprofile_cell_navigation(nav, profile)

    def test_absent_evidence_does_not_accept_cached_verification(self):
        nav = {'verified_physx_occupancy': {'untrusted': True}}
        verify_navigation_evidence(nav, None, None, None)
        self.assertNotIn('verified_physx_occupancy', nav)
