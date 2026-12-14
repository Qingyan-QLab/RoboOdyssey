"""Arrival is tied to obstacle-verified regions, including nearby walls."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from roboodyssey.evaluation.navigation import GoalRegion, GridDistance, OrderedRoute


def goal(box=None, *, kind='visit', tolerance=.8):
    box = box or {'min': [2.35, 1.95, 0.0], 'max': [2.55, 2.15, 1.0]}
    result = {'goal_id': 'g', 'goal_kind': kind, 'target': {'object_ids': ['target']},
              'success_criteria': {'position_tolerance_m': tolerance},
              'expected_outcome': {'target_geometry': {'world_aabb_xy': box}}}
    if kind == 'revisit_place':
        result['fixed_target_geometry'] = {'world_aabb': box}
    return result


def wall_grid(*, opening=None, radius=.29, target=True):
    wall = np.zeros((45, 70), dtype=bool)
    wall[:, 20:22] = True
    if opening:
        wall[opening[0]:opening[1], 20:22] = False
    raw = wall.copy()
    if target:
        raw[19:22, 23:26] = True
    return GridDistance(raw, [0, 0], .1, radius,
                        target_blocked={'target': wall})


class ObstacleAwareArrivalTests(unittest.TestCase):
    def test_complete_wall_rejects_nearby_robot_and_wrong_side_goal_seeds(self):
        grid = wall_grid()
        route = OrderedRoute(grid, [goal()])
        wrong_side = [1.65, 2.05]
        self.assertTrue(grid.walkable(wrong_side))
        self.assertFalse(route.reached(wrong_side, 0))
        self.assertFalse(route.masks[0][:, :20].any())
        self.assertTrue(math.isinf(route.distance(wrong_side, 0)))
        self.assertTrue(route.reached([2.95, 2.05], 0))

    def test_detour_through_door_is_reachable_but_not_already_arrived(self):
        grid = wall_grid(opening=(30, 40))
        route = OrderedRoute(grid, [goal()])
        wrong_side = [1.65, 2.05]
        self.assertFalse(route.reached(wrong_side, 0))
        distance = route.distance(wrong_side, 0)
        self.assertTrue(math.isfinite(distance))
        self.assertGreater(distance, .8)
        self.assertTrue(route.reached([2.95, 2.05], 0))

    def test_narrow_opening_does_not_admit_robot_sized_approach(self):
        route = OrderedRoute(wall_grid(opening=(19, 22)), [goal()])
        self.assertFalse(route.reached([1.65, 2.05], 0))
        self.assertTrue(math.isinf(route.distance([1.65, 2.05], 0)))

    def test_slit_immediately_before_target_is_not_hidden_by_stop_clearance(self):
        wall = np.zeros((40, 60), dtype=bool)
        wall[:, 20] = True
        wall[19:22, 20] = False  # only .3m wide, narrower than the avatar
        raw = wall.copy()
        raw[20:21, 21:24] = True
        grid = GridDistance(raw, [0, 0], .1, .29, target_blocked={'target': wall})
        target = goal({'min': [2.11, 2.01], 'max': [2.3, 2.09]})
        point = [1.65, 2.05]
        self.assertTrue(grid.walkable(point))
        self.assertTrue(grid.unobstructed_segment(point, [2.11, 2.05], wall))
        self.assertFalse(GoalRegion(grid, target).reached(point))
        self.assertTrue(math.isinf(grid.between(point, [2.95, 2.05])))

    def test_small_wall_backed_target_can_be_approached_from_its_front(self):
        wall = np.zeros((40, 60), dtype=bool)
        wall[:, 20:22] = True
        raw = wall.copy()
        raw[20:21, 22:24] = True
        grid = GridDistance(raw, [0, 0], .1, .29, target_blocked={'target': wall})
        target = goal({'min': [2.21, 2.01], 'max': [2.3, 2.09]})
        point = [2.75, 2.05]
        # A circle centred on the surface would overlap the backing wall, but
        # no obstacle lies between the standing robot and the front surface.
        self.assertFalse(grid._clear(wall, grid.radius, [2.3, 2.05], boundary=True))
        self.assertTrue(GoalRegion(grid, target).reached(point))

    def test_no_wall_accepts_same_distance_and_does_not_double_tolerance(self):
        blocked = np.zeros((45, 70), dtype=bool)
        route = OrderedRoute(GridDistance(blocked, [0, 0], .1, .29), [goal()])
        self.assertTrue(route.reached([1.65, 2.05], 0))
        self.assertFalse(route.reached([.95, 2.05], 0))
        self.assertGreater(route.distance([.95, 2.05], 0), 0)

    def test_occupied_target_does_not_require_avatar_to_enter_object(self):
        grid = wall_grid()
        route = OrderedRoute(grid, [goal()])
        self.assertFalse(grid.walkable([2.45, 2.05]))
        self.assertFalse(route.reached([2.45, 2.05], 0))
        self.assertTrue(route.reached([2.95, 2.05], 0))
        # Lacking a target exclusion layer is conservative, never a fallback
        # to the old Euclidean success rule.
        raw_only = GridDistance(grid.raw, grid.origin, grid.resolution, grid.radius)
        self.assertFalse(GoalRegion(raw_only, goal()).reached([2.95, 2.05]))

    def test_target_exclusion_keeps_wall_in_overlapping_target_box(self):
        grid = wall_grid(target=False)
        # A large object bounding box overlaps a structural wall. The
        # separate target layer must retain that wall even inside the AABB.
        box = {'min': [2.05, 1.95], 'max': [2.55, 2.15]}
        route = OrderedRoute(grid, [goal(box)])
        self.assertFalse(route.reached([1.65, 2.05], 0))
        np.testing.assert_array_equal(grid.target_blocked['target'][:, 20:22], True)

    def test_target_height_layer_allows_tabletop_but_keeps_wall(self):
        raw = np.zeros((45, 70), dtype=bool)
        raw[17:25, 23:30] = True  # supporting table and the target
        wall = np.zeros_like(raw)
        grid = GridDistance(raw, [0, 0], .1, .29, target_blocked={'target': wall})
        self.assertTrue(GoalRegion(grid, goal()).reached([1.95, 2.05]))
        wall[:, 20:22] = True
        raw |= wall
        grid = GridDistance(raw, [0, 0], .1, .29, target_blocked={'target': wall})
        self.assertFalse(GoalRegion(grid, goal()).reached([1.65, 2.05]))

    def test_corner_touching_ray_cannot_slip_between_obstacles(self):
        raw = np.zeros((40, 40), dtype=bool)
        raw[19, 20] = raw[20, 19] = True
        box = {'min': [2.15, 2.15], 'max': [2.15, 2.15]}
        grid = GridDistance(raw, [0, 0], .1)
        self.assertFalse(GoalRegion(grid, goal(box)).reached([1.95, 1.95]))

    def test_revisit_uses_original_place_geodesic_without_cross_wall_seeds(self):
        box = {'min': [2.9, 2.0], 'max': [3.0, 2.1]}
        target = goal(box, kind='revisit_place', tolerance=1.4)
        grid = wall_grid(target=False)
        route = OrderedRoute(grid, [target])
        self.assertFalse(route.reached([1.65, 2.05], 0))
        self.assertFalse(route.masks[0][:, :20].any())
        self.assertTrue(route.reached([3.55, 2.05], 0))
        self.assertTrue(route.reached([2.95, 2.05], 0))

    def test_empty_arrival_region_is_explicitly_unreachable(self):
        raw = np.ones((10, 10), dtype=bool)
        grid = GridDistance(raw, [0, 0], .1)
        route = OrderedRoute(grid, [goal({'min': [.4, .4], 'max': [.5, .5]})])
        self.assertFalse(route.reached([.45, .45], 0))
        self.assertFalse(route.masks[0].any())
        self.assertTrue(math.isinf(route.distance([.45, .45], 0)))

    def test_reference_round_trip_preserves_target_layers_and_arrival(self):
        grid = wall_grid(opening=(30, 40))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'reference.npz'
            grid.save(path)
            restored = GridDistance.load(path)
        np.testing.assert_array_equal(grid.raw, restored.raw)
        np.testing.assert_array_equal(grid.target_blocked['target'], restored.target_blocked['target'])
        original = OrderedRoute(grid, [goal()])
        replay = OrderedRoute(restored, [goal()])
        self.assertEqual(original.reached([1.65, 2.05], 0), replay.reached([1.65, 2.05], 0))
        self.assertEqual(original.distance([1.65, 2.05], 0), replay.distance([1.65, 2.05], 0))

    def test_cached_region_does_not_change_when_callers_mutate_goal(self):
        target = goal()
        grid = wall_grid()
        route = OrderedRoute(grid, [target])
        region = GoalRegion(grid, target)
        target['expected_outcome']['target_geometry']['world_aabb_xy']['min'][0] = 1.
        target['success_criteria']['position_tolerance_m'] = 100.
        target['target']['object_ids'][0] = 'different_object'
        self.assertEqual(route.goals[0]['target']['object_ids'], ['target'])
        self.assertEqual(route.goals[0]['success_criteria']['position_tolerance_m'], .8)
        self.assertEqual(route.regions[0].box['min'][0], 2.35)
        self.assertEqual(region.box['min'][0], 2.35)
        self.assertFalse(route.reached([1.65, 2.05], 0))


class PhysxReferenceTests(unittest.TestCase):
    def test_isaac_51_private_cooking_interface_and_legacy_usd_stage(self):
        from roboodyssey.scenes.request_evidence import _composition_errors, _cooking_interface
        public = object()
        private = object()
        physx = SimpleNamespace(
            get_physx_cooking_interface=lambda: public,
            get_physx_cooking_private_interface=lambda: private,
        )
        self.assertIs(_cooking_interface(physx), private)
        self.assertEqual(_composition_errors(SimpleNamespace()), ())
        stage = SimpleNamespace(GetCompositionErrors=lambda: ['bad-reference'])
        self.assertEqual(_composition_errors(stage), ('bad-reference',))

    def setUp(self):
        from copy import deepcopy
        from roboodyssey.contracts.raster import derive_navigation
        from roboodyssey.contracts.doors import POLICY, profile_digest
        from roboodyssey.scenes.request_evidence import NAVIGATION_GEOMETRY_VERSION
        self.rooms = [{'room_id': 'room', 'boundary_polygon': [[0,0], [4,0], [4,4], [0,4]]}]
        self.obj = {'object_id': 'cabinet', 'category': 'cabinet', 'room_id': 'room',
                    'geometry': {'world_aabb': {'min': [1,1,0], 'max': [3,3,1]}}}
        grid = derive_navigation(self.rooms, [], resolution=.1, robot_radius=0)
        height, width = len(grid['room_labels']), len(grid['room_labels'][0])
        self.setup = {'schema_version': 1, 'policy': POLICY, 'doors': [], 'inputs': {'scene': 'hash'}}
        self.record = {'initial_geometry': deepcopy(self.obj['geometry']),
                       'reference_geometry': deepcopy(self.obj['geometry']),
                       'whole_height_sampled': True, 'static': [[11,y] for y in range(11,31)]
                       + [[30,y] for y in range(11,31)] + [[x,30] for x in range(11,31)], 'dynamic': []}
        self.source = {'version': NAVIGATION_GEOMETRY_VERSION, 'complete': True,
            'inputs': {'scene': 'hash'}, 'door_state_sha256': profile_digest(self.setup),
            'origin_xy': grid['origin_xy'], 'resolution': .1, 'width': width, 'height': height,
            'floor_height': 0., 'collision_state_sha256': 'state', 'source_roots': ['/root'],
            'ground_cells': [[x,y] for y in range(height) for x in range(width)
                             if grid['room_labels'][y][x]], 'static_cells': [[35,35]],
            'objects': {'cabinet': self.record}}
        self.setup['navigation_geometry'] = self.source

    def grid(self, objects=None):
        from roboodyssey.contracts.raster import derive_navigation
        return derive_navigation(self.rooms, [self.obj] if objects is None else objects,
            resolution=.1, robot_radius=.29, environment_setup=self.setup)

    def test_hollow_cabinet_and_frame_preserve_free_space_and_actual_panels(self):
        grid = self.grid()
        self.assertFalse(grid['static_occupancy'][20][20])
        self.assertTrue(grid['static_base_occupancy'][20][11])
        self.assertTrue(grid['static_base_occupancy'][35][35])
        self.assertEqual(grid['method'], 'physx_cell_circle_grid')

    def test_missing_initial_geometry_cannot_silently_fill_an_aabb(self):
        del self.record['initial_geometry']
        with self.assertRaisesRegex(ValueError, 'missing initial_geometry'):
            self.grid()

    def test_incomplete_or_stale_evidence_never_yields_a_map(self):
        from copy import deepcopy
        for key, bad in [('complete', False), ('version', 'unknown'), ('resolution', .05),
                         ('door_state_sha256', 'wrong'), ('inputs', {'scene': 'other'})]:
            source = deepcopy(self.source)
            self.source[key] = bad
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'inconsistent'):
                self.grid()
            self.source.clear()
            self.source.update(source)

    def test_moving_and_holding_do_not_resurrect_initial_occupancy(self):
        from copy import deepcopy
        from roboodyssey.contracts.placement import translated_entity
        self.record['static'] = [[11,11]]
        self.obj['geometry']['world_aabb'] = {'min':[1,1,0], 'max':[1.2,1.2,.2]}
        self.record.update(initial_geometry=deepcopy(self.obj['geometry']),
                           reference_geometry=deepcopy(self.obj['geometry']))
        moved = translated_entity(self.obj, {'min':[2,1,0], 'max':[2.2,1.2,.2]}, 'room')
        grid = self.grid([moved])
        self.assertFalse(grid['static_base_occupancy'][11][11])
        self.assertTrue(grid['static_base_occupancy'][11][21])
        moved['held'] = True
        moved['geometry']['world_aabb'] = {'min':[2,1,2], 'max':[2.2,1.2,2.2]}
        self.assertFalse(self.grid([moved])['static_base_occupancy'][11][21])
        self.assertFalse(self.grid([])['static_base_occupancy'][11][11])

    def test_height_limited_cells_require_resampling_when_lowered(self):
        from roboodyssey.contracts.placement import translated_entity
        self.record['whole_height_sampled'] = False
        moved = translated_entity(self.obj, {'min':[1,1,.2], 'max':[3,3,1.2]}, 'room')
        with self.assertRaisesRegex(ValueError, 'fresh PhysX samples'):
            self.grid([moved])

    def test_live_object_samples_override_frozen_cells(self):
        from copy import deepcopy
        live = deepcopy(self.obj)
        live['geometry']['navigation'] = {**self.record, 'static': [[20,20]]}
        grid = self.grid([live])
        self.assertFalse(grid['static_base_occupancy'][20][11])
        self.assertTrue(grid['static_base_occupancy'][20][20])

    def test_runtime_reuses_verified_shape_state_and_binds_live_anchor(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from unittest.mock import patch
        from roboodyssey.scenes.request_evidence import runtime_navigation_geometry
        env = SimpleNamespace(_environment_setup=self.setup, stage=object())
        objects = {'cabinet': deepcopy(self.obj)}
        with patch('roboodyssey.scenes.request_evidence.collision_state', return_value='state'), \
             patch('roboodyssey.scenes.request_evidence.sample_navigation_geometry') as sample:
            runtime_navigation_geometry(env, objects)
            sample.assert_not_called()
        self.assertEqual(objects['cabinet']['geometry']['navigation']['initial_geometry'], self.record['initial_geometry'])
        objects['cabinet']['geometry']['navigation']['static'].clear()
        self.assertTrue(self.record['static'])

    def test_npz_round_trip_preserves_baselines_and_read_path(self):
        from roboodyssey.contracts.navigation_io import read_navigation_npz, write_navigation_npz
        grid = self.grid()
        grid['scene_id'] = 'test'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'navigation.npz'
            write_navigation_npz(path, grid)
            restored = read_navigation_npz(path)
        self.assertEqual(restored['environment_setup'], self.setup)
        self.setup = restored['environment_setup']
        self.assertFalse(self.grid()['static_base_occupancy'][20][20])

    def test_circle_inflation_matches_runtime_at_edges_and_tangency(self):
        from roboodyssey.contracts.raster import _inflate_occupancy
        raw = np.zeros((40,40), dtype=bool)
        raw[20,20] = True
        for radius in (0., .025, .29, .3):
            np.testing.assert_array_equal(_inflate_occupancy(raw.tolist(), radius, .05),
                                          GridDistance(raw, [0,0], .05, radius).blocked)
        self.assertFalse(_inflate_occupancy(raw.tolist(), .29, .05)[26][26])


class HeldGeometrySamplingTests(unittest.TestCase):
    def test_excluded_held_collider_is_not_required_or_rasterized(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest('USD libraries unavailable')
        from roboodyssey.scenes.request_evidence import sample_navigation_geometry
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        for path, center in [('/root/ground', (0., 0., -.1)),
                             ('/root/wall', (0., 0., .5)),
                             ('/root/bag/mesh', (.5, .5, .5))]:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(.2)
            cube.AddTranslateOp().Set(center)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        def overlap(half, center, rotation, callback, any_hit):
            # The held body's newly authored pose has no cooked shape yet.
            # A stale held hit may still occur during full-cell rasterization.
            paths = ['/root/ground', '/root/wall']
            if half[2] > .7:
                paths.append('/root/bag/mesh')
            for path in paths:
                callback(SimpleNamespace(collision=path, rigid_body=path))
        def ray(origin, direction, distance, callback):
            callback(SimpleNamespace(collision='/root/ground', normal=(0, 0, 1),
                                     position=(origin[0], origin[1], 0)))
        query = SimpleNamespace(overlap_box=overlap, raycast_all=ray)
        objects = [{'object_id': 'bag', 'prim_path': '/root/bag', 'held': True,
                    'geometry': {'world_aabb': {'min': [.4, .4, .4], 'max': [.6, .6, .6]}}}]
        rooms = [{'floor_height': 0., 'floor_geometry_source': '/root/ground'}]
        grid = {'origin_xy': [0., 0.], 'resolution': 1., 'room_labels': [[1]]}
        carb = SimpleNamespace(Float3=lambda *v: v, Float4=lambda *v: v)
        with patch.dict('sys.modules', {'carb': carb}):
            result = sample_navigation_geometry(stage, objects, rooms, grid, inputs={},
                door_state_sha256='door', query=query, excluded_paths=['/root/bag'])
            self.assertEqual(result['objects']['bag']['static'], [])
            self.assertEqual(result['objects']['bag']['dynamic'], [])
            self.assertEqual(result['collision_paths'], ['/root/wall'])
            self.assertEqual(result['static_cells'], [[0, 0]])
            with self.assertRaisesRegex(RuntimeError, 'enabled collider missing.*bag/mesh'):
                sample_navigation_geometry(stage, objects, rooms, grid, inputs={},
                    door_state_sha256='door', query=query)


if __name__ == '__main__':
    unittest.main()


class ArchivedNavigationRefreshTests(unittest.TestCase):
    def test_refresh_uses_metric_radius_and_resolution(self):
        from types import SimpleNamespace
        from roboodyssey.scenes.isaac_env import IsaacVLNEnv
        raw = np.zeros((20, 20), dtype=np.uint8)
        raw[10, 10] = 1
        env = IsaacVLNEnv.__new__(IsaacVLNEnv)
        env._environment_setup = {'verified': True}
        env._held_object = None
        env._resolution = .05
        env._np = np
        env._navigation = {}
        env._archived_collision = SimpleNamespace(radius=.29,
            layers=lambda objects: (raw.tolist(), np.zeros_like(raw).tolist()))
        env._refresh_vlm_navigation(measured_state={'objects': {}})
        expected = GridDistance(raw, [0, 0], .05, .29).blocked
        np.testing.assert_array_equal(env._static, expected)
        np.testing.assert_array_equal(env._static_base, raw)
