import math
import json
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np

from roboodyssey.scenes.camera import SceneCamera


class SceneCameraTests(unittest.TestCase):
    def test_rectangular_resolution_preserves_horizontal_fov_and_closes_once(self):
        camera = Mock()
        with patch('roboodyssey.scenes.camera.sha256_file', return_value='asset_hash'), \
             patch('roboodyssey.scenes.camera.open_scene_stage', return_value=(object(), Mock())), \
             patch('roboodyssey.scenes.camera.create_camera', return_value=camera), \
             patch('roboodyssey.scenes.camera.apply_scene_lighting', return_value={'mode': 'benchmark_fill'}) as lighting, \
             patch('roboodyssey.contracts.doors.apply_open_doors', return_value={}):
            sensor = SceneCamera('/unused.usdz', resolution=(640, 480), horizontal_fov_degrees=100)
        horizontal = camera.set_horizontal_aperture.call_args.args[0]
        vertical = camera.set_vertical_aperture.call_args.args[0]
        self.assertAlmostEqual(horizontal, 48*math.tan(math.radians(50)))
        self.assertAlmostEqual(vertical/horizontal, 480/640)
        lighting.assert_called_once()
        camera.get_rgb.return_value = np.ones((480, 640, 3), np.uint8)
        sensor.capture([1, 2, 3], [0, 0, 0, 1])
        first = sensor.last_capture_metadata
        self.assertEqual(first['state_source'], 'preparation')
        self.assertEqual(first['state_identity']['scene_asset_sha256'], 'asset_hash')
        self.assertIn('lighting_sha256', first['state_identity'])
        self.assertEqual(first['lighting']['mode'], 'benchmark_fill')
        sensor.capture([2, 2, 3], [0, 0, 0, 1])
        second = sensor.last_capture_metadata
        self.assertEqual(second['frame_id'], first['frame_id']+1)
        self.assertEqual(second['state_version'], first['state_version'])
        self.assertNotEqual(second['camera_pose'], first['camera_pose'])
        self.assertEqual(second['image_sha256'], first['image_sha256'])
        camera.get_rgb.return_value = np.zeros((480, 640, 3), np.uint8)
        with self.assertRaisesRegex(RuntimeError, 'all-black'):
            sensor.capture([1, 2, 3], [0, 0, 0, 1])
        self.assertEqual(sensor.last_capture_metadata['frame_id'], 2)
        sensor.close()
        sensor.close()
        camera.destroy.assert_called_once()

    def test_shared_default_lighting_matches_original_runtime_and_authored_is_explicit(self):
        from roboodyssey.scenes.lighting import LightingConfig, apply_scene_lighting
        from roboodyssey.scenes.isaac_env import EnvConfig
        self.assertEqual(EnvConfig().lighting, LightingConfig())
        usd_lux = SimpleNamespace(DomeLight=Mock(), DistantLight=Mock())
        usd_geom = SimpleNamespace(XformCommonAPI=Mock())
        gf = SimpleNamespace(Vec3f=lambda *xyz: xyz)
        with patch.dict('sys.modules', {'pxr': SimpleNamespace(Gf=gf, UsdGeom=usd_geom, UsdLux=usd_lux)}):
            value = apply_scene_lighting('stage')
        self.assertEqual(value['dome_intensity'], 3000.)
        self.assertEqual(value['fill_intensity'], 800.)
        self.assertEqual(value, json.loads(json.dumps(value)))
        usd_lux.DomeLight.Define.assert_called_once_with('stage', '/World/BenchmarkRuntime/DomeLight')
        usd_lux.DomeLight.Define.return_value.CreateIntensityAttr.assert_called_once_with(3000.)
        usd_geom.XformCommonAPI.return_value.SetRotate.assert_called_once_with((25., -20., -35.))
        self.assertEqual(apply_scene_lighting(None, LightingConfig(mode='authored'))['mode'], 'authored')
        with self.assertRaises(ValueError):
            LightingConfig(dome_intensity=-1)


class SimulationAppLaunchTests(unittest.TestCase):
    def test_provider_settings_and_ready_after_constructor(self):
        import hashlib
        import os
        from pathlib import Path
        import tempfile
        from roboodyssey.scenes.isaac_backend import simulation_app

        reader, writer = os.pipe()
        os.set_blocking(reader, False)
        try:
            with tempfile.TemporaryDirectory() as directory:
                experience = Path(directory) / 'headless.kit'
                experience.write_text('[package]\n')
                env = {'SESSION_RUNTIME_PROVIDER': 'cpfs',
                       'BUILDER_ISAAC_EXPERIENCE': str(experience),
                       'BUILDER_ISAAC_EXPERIENCE_SHA256': hashlib.sha256(experience.read_bytes()).hexdigest(),
                       'BUILDER_PHYSICAL_GPU': '3', 'CUDA_VISIBLE_DEVICES': '3',
                       'BUILDER_ISAAC_CPU_THREADS': '8',
                       'BUILDER_ISAAC_EXTRA_ARGS': '["--/app/cache=/owned/cache"]',
                       'SESSION_ISAAC_READY_FD': str(writer)}
                app = Mock()
                def construct(settings, **kwargs):
                    with self.assertRaises(BlockingIOError):
                        os.read(reader, 1)
                    self.assertEqual(settings, {'headless': True, 'active_gpu': 3,
                        'physics_gpu': 0, 'multi_gpu': False, 'limit_cpu_threads': 8,
                        'extra_args': ['--existing', '--/app/cache=/owned/cache']})
                    self.assertEqual(kwargs, {'experience': str(experience)})
                    return app
                settings = {'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                            'extra_args': ['--existing']}
                with patch.dict(os.environ, env, clear=True), \
                     patch.dict('sys.modules', {'isaacsim': SimpleNamespace(SimulationApp=construct)}):
                    self.assertIs(simulation_app(settings), app)
                    writer = None  # The helper closes its dedicated descriptor.
                    self.assertNotIn('SESSION_ISAAC_READY_FD', os.environ)
                    self.assertEqual(os.read(reader, 2), b'R')
                    self.assertEqual(os.read(reader, 1), b'')
                self.assertEqual(settings['active_gpu'], 0)
                self.assertEqual(settings['extra_args'], ['--existing'])
        finally:
            os.close(reader)
            if writer is not None:
                os.close(writer)

    def test_bad_provider_settings_never_start_kit(self):
        import os
        from roboodyssey.scenes.isaac_backend import simulation_app
        constructor = Mock()
        for env in ({'SESSION_RUNTIME_PROVIDER': 'cpfs'},
                    {'BUILDER_ISAAC_EXTRA_ARGS': '{}'},
                    {'BUILDER_ISAAC_CPU_THREADS': '0'},
                    {'BUILDER_PHYSICAL_GPU': '-1'},
                    {'BUILDER_ISAAC_EXPERIENCE': '/missing.kit',
                     'BUILDER_ISAAC_EXPERIENCE_SHA256': '0' * 64},
                    {'SESSION_ISAAC_READY_FD': '1'}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), \
                 patch.dict('sys.modules', {'isaacsim': SimpleNamespace(SimulationApp=constructor)}):
                with self.assertRaises(ValueError):
                    simulation_app({'headless': True})
        constructor.assert_not_called()

    def test_constructor_failure_does_not_signal_ready(self):
        import os
        from roboodyssey.scenes.isaac_backend import simulation_app
        reader, writer = os.pipe()
        os.set_blocking(reader, False)
        try:
            with patch.dict(os.environ, {'SESSION_ISAAC_READY_FD': str(writer)}, clear=True), \
                 patch.dict('sys.modules', {'isaacsim': SimpleNamespace(
                     SimulationApp=Mock(side_effect=RuntimeError('startup failed')))}):
                with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                    simulation_app()
                with self.assertRaises(BlockingIOError):
                    os.read(reader, 1)
        finally:
            os.close(reader)
            os.close(writer)

    def test_ordinary_start_preserves_settings_and_viewer_experience(self):
        import os
        from roboodyssey.scenes.isaac_backend import simulation_app
        constructor = Mock()
        with patch.dict(os.environ, {}, clear=True), \
             patch.dict('sys.modules', {'isaacsim': SimpleNamespace(SimulationApp=constructor)}):
            simulation_app({'headless': False}, experience='/apps/full.kit')
            constructor.assert_called_once_with({'headless': False}, experience='/apps/full.kit')
            constructor.reset_mock()
            simulation_app({'headless': True})
            constructor.assert_called_once_with({'headless': True})


if __name__ == '__main__':
    unittest.main()
