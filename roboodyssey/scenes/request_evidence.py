"""Private USD state and rendered instance evidence for contextual requests."""
from copy import deepcopy
import time


NAVIGATION_GEOMETRY_VERSION = 'physx_cell_occupancy_v2'


def _cooking_interface(physx):
    """Return cooking statistics across Isaac PhysX namespace changes."""
    cooking = physx.get_physx_cooking_interface()
    if hasattr(cooking, 'get_cooking_statistics'):
        return cooking
    private = getattr(physx, 'get_physx_cooking_private_interface', None)
    if private is None:  # Isaac releases before the private interface moved.
        from omni.physx.scripts.ifaces import get_physx_cooking_private_interface
        private = get_physx_cooking_private_interface
    return private()


def _composition_errors(stage):
    """Read composition diagnostics when exposed by this OpenUSD build."""
    getter = getattr(stage, 'GetCompositionErrors', None)
    return tuple(getter()) if getter is not None else ()


def collision_state(stage, roots, excluded_paths=()):
    """Identity of the composed source collisions, including articulated parts."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from ..artifacts.layout import json_digest
    values = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not any(path == root or path.startswith(root + '/') for root in roots):
            continue
        if any(path == root or path.startswith(root + '/') for root in excluded_paths):
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            values.append([path, bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
                           [[round(float(v), 10) for v in row] for row in matrix],
                           {name: str(prim.GetAttribute(name).Get()) for name in (
                               'points', 'faceVertexCounts', 'faceVertexIndices', 'physics:approximation',
                               'size', 'radius', 'height', 'axis') if prim.GetAttribute(name)}])
    if not values:
        raise ValueError('source stage has no collision shapes')
    return json_digest(values)


def wait_navigation_cooking(timeout_s=300.):
    """Require two stable completed snapshots; zero pending once is insufficient."""
    import omni.kit.app
    import omni.physx as physx
    cooking, previous, stable = _cooking_interface(physx), None, 0
    deadline = time.monotonic()+timeout_s
    while stable < 2:
        if time.monotonic() > deadline:
            raise TimeoutError('PhysX reference collision cooking did not finish')
        omni.kit.app.get_app().update()
        stats = cooking.get_cooking_statistics()
        current = (stats.total_scheduled_tasks, stats.total_finished_tasks)
        stable = stable+1 if current == previous and current[0] == current[1] else 0
        previous = current


def sample_navigation_geometry(stage, objects, rooms, grid, *, inputs, door_state_sha256,
                               query=None, timeout_s=300., max_queries=100000, excluded_paths=()):
    """Sample cooked PhysX shapes, preserving ownership and baseline geometry.

    Full-cell columns retain mesh, convex, SDF and primitive cooking semantics.
    This is a conservative 2-D reference, not a chassis support/route verdict.
    Low thresholds/carpet are obstacles; no five-centimetre clearance is used.
    The caller owns a fully attached and synchronised PhysX scene.
    """
    import carb
    from pxr import Usd, UsdGeom, UsdPhysics
    if query is None:
        from omni.physx import get_physx_scene_query_interface
        query = get_physx_scene_query_interface()
    if abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1e-6 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('PhysX reference navigation requires metres and Z-up')
    errors = [str(error) for error in _composition_errors(stage)]
    if errors:
        raise ValueError('incomplete source USD composition: ' + '; '.join(errors))
    floors = {float(room.get('floor_height', 0.)) for room in rooms if room.get('navigable', True)}
    if len(floors) != 1:
        raise ValueError('PhysX reference grid requires one floor height')
    floor = next(iter(floors))
    ground_paths = {path for room in rooms for path in ([room.get('floor_geometry_source')] if isinstance(room.get('floor_geometry_source'), str) else room.get('floor_geometry_source', []))}
    if None in ground_paths or not all(stage.GetPrimAtPath(path) for path in ground_paths):
        raise ValueError('PhysX reference needs authored floor geometry paths')
    roots = sorted([(obj['prim_path'], obj) for obj in objects], key=lambda row: len(row[0]), reverse=True)
    source_roots = sorted({path.split('/')[1] for path, _ in roots})
    source_roots = ['/' + path for path in source_roots]
    identity = collision_state(stage, source_roots, excluded_paths)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    collision_bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'], False, True)
    records = {}
    for path, obj in roots:
        world = _world_range(bbox, stage.GetPrimAtPath(path), {p for p, _ in roots if p != path})
        if world.IsEmpty():
            measured = deepcopy(obj['geometry']['world_aabb'])
        else:
            measured = {'min': list(world.GetMin()), 'max': list(world.GetMax())}
        records[obj['object_id']] = {
            'initial_geometry': {'world_aabb': measured},
            'reference_geometry': deepcopy(obj['geometry']), 'static': [], 'dynamic': [],
            'whole_height_sampled': measured['min'][2] >= floor-1e-6 and measured['max'][2] <= floor+1.5}
    origin, resolution = grid['origin_xy'], float(grid['resolution'])
    height, width = len(grid['room_labels']), len(grid['room_labels'][0])
    static, ground, hits_seen = [], [], set()
    structural_supports = set()
    start, count = time.monotonic(), 0
    def budget():
        nonlocal count
        count += 1
        if count > max_queries or time.monotonic()-start > timeout_s:
            raise TimeoutError('PhysX reference sampling budget exceeded; no complete map')
    def under(path, root):
        return path == root or path.startswith(root + '/')
    # A parser/cooking failure must not silently remove a source collider.
    # Verify each relevant authored collider can be found in its own envelope.
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if (not any(under(path, root) for root in source_roots)
                or any(under(path, root) for root in excluded_paths)
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            continue
        # Some authored thresholds share a triangle mesh with the walls. A
        # coplanar upward face can support the robot regardless of its name;
        # tracked objects and rigid bodies must not become structural ground.
        ancestor = prim
        rigid = False
        while ancestor and not ancestor.IsPseudoRoot():
            rigid |= ancestor.HasAPI(UsdPhysics.RigidBodyAPI)
            ancestor = ancestor.GetParent()
        if not rigid and not any(under(path, root) for root, _ in roots):
            structural_supports.add(path)
        box = collision_bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError('enabled collider has no bounds: ' + path)
        low, high = box.GetMin(), box.GetMax()
        if high[2] < floor-1e-4 or low[2] > floor+1.5:
            continue
        found = False
        def verify_hit(hit):
            nonlocal found
            found |= str(hit.collision) == path
            return True
        budget()
        query.overlap_box(carb.Float3(*[(high[i]-low[i])/2+1e-4 for i in range(3)]),
            carb.Float3(*[(high[i]+low[i])/2 for i in range(3)]), carb.Float4(0,0,0,1), verify_hit, False)
        if not found:
            raise RuntimeError('enabled collider missing from cooked PhysX scene: ' + path)
    for y in range(height):
        for x in range(width):
            wx, wy = origin[0]+(x+.5)*resolution, origin[1]+(y+.5)*resolution
            supported = False
            def floor_hit(hit):
                nonlocal supported
                path = str(hit.collision)
                if ((any(under(path, root) for root in ground_paths)
                         or path in structural_supports)
                        and float(hit.normal[2]) >= .99
                        and abs(float(hit.position[2])-floor) <= 1e-4):
                    supported = True
                return True
            budget()
            query.raycast_all(carb.Float3(wx, wy, floor+.15), carb.Float3(0, 0, -1), .3, floor_hit)
            if supported:
                ground.append([x, y])
            hits = set()
            def collect(hit):
                path = str(hit.collision)
                if (any(under(path, root) for root in source_roots)
                        and not any(under(path, root) for root in excluded_paths)
                        and not any(under(path, root) for root in ground_paths)):
                    hits.add((path, str(hit.rigid_body)))
                return True
            budget()
            query.overlap_box(carb.Float3(resolution/2, resolution/2, (1.5-1e-6)/2),
                carb.Float3(wx, wy, floor+(1.5+1e-6)/2), carb.Float4(0, 0, 0, 1), collect, False)
            for path, body in sorted(hits):
                hits_seen.add(path)
                owner = next((obj for root, obj in roots if under(path, root)), None)
                if owner is None:
                    static.append([x, y])
                    continue
                moving = any(b.get('prim_path') == body and b.get('enabled') and not b.get('kinematic')
                             for b in owner.get('physics', {}).get('rigid_bodies', []))
                layer = 'dynamic' if moving and owner.get('category') != 'door' else 'static'
                records[owner['object_id']][layer].append([x, y])
    if not ground or not hits_seen:
        raise RuntimeError('PhysX scene query returned no ground or obstacles; cannot certify readiness')
    if collision_state(stage, source_roots, excluded_paths) != identity:
        raise RuntimeError('source collisions changed while sampling')
    for record in records.values():
        for key in ('static', 'dynamic'):
            record[key] = [list(cell) for cell in sorted(set(map(tuple, record[key])))]
    return {'version': NAVIGATION_GEOMETRY_VERSION, 'inputs': deepcopy(inputs),
            'door_state_sha256': door_state_sha256, 'resolution': resolution,
            'origin_xy': list(origin), 'width': width, 'height': height, 'floor_height': floor,
            'column_z_m': [floor+1e-6, floor+1.5], 'source_roots': source_roots,
            'collision_state_sha256': identity, 'ground_cells': ground,
            'static_cells': [list(cell) for cell in sorted(set(map(tuple, static)))],
            'objects': records, 'collision_paths': sorted(hits_seen), 'queries': count,
            'elapsed_s': time.monotonic()-start, 'complete': True}


class CollisionIdentityCache:
    """Cache only between USD change notices; retain the exact source digest.

    Retain invalidation for prototype, ancestor,
    collider and composition edits.
    """
    def __init__(self, stage):
        from pxr import Tf, Usd
        self.stage = stage
        self.values = {}
        self.geometry = None
        self.generation = 0
        self.last_change = str()
        self.notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self.invalidate, stage)

    def invalidate(self, notice, sender):
        # Only ordinary transform value changes outside every collision tree
        # can be ignored. USD composition, prototypes and ancestors stay strict.
        if not self.values:
            return
        if not notice.GetResyncedPaths():
            paths = notice.GetChangedInfoOnlyPaths()
            if paths and all(self._unrelated_transform(p) for p in paths):
                return
        self.generation += 1
        paths = list(notice.GetResyncedPaths()) or list(notice.GetChangedInfoOnlyPaths())
        self.last_change = str(paths[0]) if paths else 'unknown'
        self.geometry = None
        self.values.clear()

    def _unrelated_transform(self, path):
        if not path.IsPropertyPath() or not (
                path.name.startswith('xformOp:') or str(path).startswith('/Render/')):
            return False
        owner = path.GetPrimPath()
        if not owner.IsAbsolutePath() or str(owner).startswith('/__'):
            return False
        for roots, _ in self.values:
            for root in roots:
                from pxr import Sdf
                source = Sdf.Path(root)
                if owner.HasPrefix(source) or source.HasPrefix(owner):
                    return False
        return True

    def get(self, roots, excluded_paths=()):
        key = (tuple(roots), tuple(excluded_paths))
        if key not in self.values:
            self.values[key] = collision_state(self.stage, roots, excluded_paths)
        return self.values[key]

    def close(self):
        self.notice.Revoke()


def runtime_navigation_geometry(env, objects):
    """Re-measure changed collisions; never fall back to an object's envelope."""
    setup = getattr(env, '_environment_setup', None) or {}
    source = setup.get('navigation_geometry')
    if source is None:
        return
    from ..contracts.doors import profile_digest
    ignored = [obj['prim_path'] for obj in objects.values() if obj.get('held')]
    identity = getattr(env, '_collision_identity_cache', None)
    if identity is None or identity.stage != env.stage:
        if identity is not None:
            identity.close()
        try:
            identity = env._collision_identity_cache = CollisionIdentityCache(env.stage)
        except ImportError:
            # CPU evidence providers may supply collision_state without USD.
            # Without change notices, always recompute; never reuse a digest.
            identity = None
    profile = getattr(env, '_frame_profile', None)
    started = time.monotonic()
    if profile is not None:
        if identity is not None:
            profile['last_change'] = identity.last_change
            profile.setdefault('digest_s', 0.)
        profile['digest_reads'] = profile.get('digest_reads', 0) + int(
            identity is None or (tuple(source['source_roots']), tuple(ignored)) not in identity.values)
    key = (identity.get(source['source_roots'], ignored) if identity is not None
           else collision_state(env.stage, source['source_roots'], ignored))
    if profile is not None:
        profile['digest_s'] = profile.get('digest_s', 0.) + time.monotonic() - started
    cached = getattr(env, '_reference_geometry_cache', None)
    if key == source['collision_state_sha256']:
        cached = source
    if cached is None or cached['collision_state_sha256'] != key:
        from omni.physx import get_physx_simulation_interface
        get_physx_simulation_interface().flush_changes()
        wait_navigation_cooking()
        cached = sample_navigation_geometry(env.stage, list(objects.values()), env._metadata['rooms'],
            env._navigation, inputs=setup['inputs'], door_state_sha256=profile_digest(
                {k: v for k, v in setup.items() if k != 'navigation_geometry'}), excluded_paths=ignored)
        env._reference_geometry_cache = cached
    if any(cached[name] != source[name] for name in ('ground_cells', 'static_cells')):
        raise RuntimeError('untracked structural geometry changed; prepare a new reference map')
    for oid, obj in objects.items():
        obj['geometry']['navigation'] = deepcopy(cached['objects'][oid])
        obj['geometry']['navigation']['reference_geometry'] = {
            'world_aabb': deepcopy(obj['geometry']['world_aabb'])}


def _independent_bounds(env):
    """Separate tracked movable children from their parent asset's geometry."""
    by_path = {path: oid for oid, path in env._prim_paths.items()}
    excluded = {}
    for oid in env._pickable:
        path = env._prim_paths.get(oid)
        if not path:
            continue
        parent = path.rsplit('/', 1)[0]
        while parent:
            if parent in by_path:
                excluded.setdefault(by_path[parent], set()).add(path)
            parent = parent.rsplit('/', 1)[0]
    return excluded


def _world_range(bbox, prim, excluded):
    from pxr import Gf

    path = str(prim.GetPath())
    if path in excluded:
        return Gf.Range3d()
    if not any(child.startswith(path + '/') for child in excluded):
        return bbox.ComputeWorldBound(prim).ComputeAlignedRange()
    result = Gf.Range3d()
    for child in prim.GetChildren():
        result.UnionWith(_world_range(bbox, child, excluded))
    return result


def runtime_state(env):
    started = time.monotonic()
    from pxr import Usd, UsdGeom
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    # Isaac returns owned objects. Do not copy this already detached graph twice.
    profile = getattr(env, '_frame_profile', None)
    result = None if profile is not None else deepcopy(env.runtime_state())
    if profile is not None:
        for metric in ('geometry_hits', 'digest_reads', 'digest_s'):
            profile.setdefault(metric, 0)
    identity = getattr(env, '_collision_identity_cache', None)
    source = (getattr(env, '_environment_setup', None) or {}).get('navigation_geometry')
    reusable = (profile is not None and identity is not None and source is not None
                and identity.stage == env.stage and not env._held_object)
    if reusable:
        roots = tuple(source['source_roots'])
        bindings = tuple((oid, env._prim_paths[oid]) for oid in env._objects)
        reusable = ((roots, ()) in identity.values
                    and all(any(p.startswith(r + '/') for r in roots) for _, p in bindings))
    if reusable:
        generation = identity.generation
        key = (generation, bindings, frozenset(env._pickable), source['collision_state_sha256'])
        if identity.geometry is not None and identity.geometry[0] == key:
            # Only round-trip in-memory primitive trees created below.
            # Never accept serialized data from files or other processes.
            import marshal
            data = marshal.loads(identity.geometry[1])
            result = dict(schema_version=1, held_object=None, door_open=sorted(env._door_open),
                          agent_pose=env.get_agent_pose(), objects={})
            for oid, current in env._objects.items():
                obj = deepcopy({k: v for k, v in current.items()
                                if k not in ('geometry', 'interaction_position', 'pose')})
                result['objects'][oid] = obj
                obj.pop('pose', None)
                obj.update(object_id=oid, held=False)
                obj['geometry'], obj['interaction_position'] = data[oid]
            result['robot_pose'] = env.get_agent_pose()
            result['floor_heights'] = {r['room_id']: r.get('floor_height', env._floor_height)
                                       for r in env._metadata['rooms']}
            profile['geometry_hits'] = profile.get('geometry_hits', 0) + 1
            profile['geometry_s'] += time.monotonic() - started
            return result
    if result is None:
        result = env.runtime_state()
    excluded = _independent_bounds(env)
    for oid,obj in result['objects'].items():
        prim=env._prim(oid)
        world = _world_range(bbox, prim, excluded.get(oid, ()))
        pivot = env._get_object_world_position(oid).tolist()
        # A geometryless grouping prim keeps its authored envelope while
        # independently tracked children retain their own live bounds.
        if world.IsEmpty() and oid in excluded:
            authored = env._initial_state['objects'][oid]['geometry']['world_aabb']
            minimum, maximum = authored['min'], authored['max']
        else:
            minimum, maximum = world.GetMin(), world.GetMax()
        obj['geometry']={'world_aabb':{'min':[float(v) for v in minimum],'max':[float(v) for v in maximum]}}
        obj.pop('pose',None)
        obj['object_id']=oid
        obj['held']=env._held_object==oid
        obj['interaction_position'] = pivot
        # Preserve the semantic membership supplied by runtime_state(), including
        # explicit world-state/placement updates. _room_at is only a 2-D robot
        # navigation label: it can merge finer rooms and overlapping floors even
        # when this object has not moved. Live bounds alone do not establish a
        # different semantic room, so do not guess without a floor-aware mapper.
    measured = time.monotonic()
    runtime_navigation_geometry(env, result['objects'])
    if reusable and generation == identity.generation and (roots, ()) in identity.values:
        import marshal
        data = {oid: (obj['geometry'], obj['interaction_position'])
                for oid, obj in result['objects'].items()}
        try:
            payload = marshal.dumps(data)
            if marshal.loads(payload) == data:
                identity.geometry = (key, payload)
        except (TypeError, ValueError):
            identity.geometry = None
    profile = getattr(env, '_frame_profile', None)
    if profile is not None:
        profile['geometry_reads'] += 1
        profile['geometry_s'] += measured - started
        profile['navigation_s'] += time.monotonic() - measured
    result['robot_pose']=env.get_agent_pose()
    result['floor_heights']={r['room_id']:r.get('floor_height',env._floor_height) for r in env._metadata['rooms']}
    return result


def observe(env, requirements):
    if not getattr(env,'_request_instance_evidence_enabled',False):
        # Instance IDs resolve to prim paths, unlike semantic class labels.
        env.camera.add_instance_id_segmentation_to_frame()
        env._request_instance_evidence_enabled=True
    previous=getattr(env,'_request_render_sequence',None)
    frame=None
    for _ in range(8):
        sequence=env.render_once()
        frame=env.camera.get_current_frame()
        stamp=frame.get('rendering_frame') if isinstance(frame,dict) else None
        segment=frame.get('instance_id_segmentation') if isinstance(frame,dict) else None
        # Camera.rendering_frame is a simulation-time ReferenceTime in Kit 6.
        # It remains constant during zero-time rendering. Freshness comes from
        # a successfully completed synchronous render, not advancing physics.
        if sequence is not None and sequence!=previous and isinstance(segment,dict) and segment.get('data') is not None:
            break
    else:
        raise RuntimeError('fresh rendered instance segmentation unavailable; inspection cannot be evaluated')
    env._request_render_sequence=sequence
    env.observation_frame_id=getattr(env,'observation_frame_id',0)+1
    labels=segment.get('info',{}).get('idToLabels')
    if not isinstance(labels,dict):raise RuntimeError('instance segmentation prim-path mapping missing')
    state=runtime_state(env)
    pose=env.get_agent_pose()
    evidence=[]
    pixels=env._np.asarray(segment['data'])
    for req in requirements:
        oid=req['object_id'];path=env._prim_paths[oid]
        ids=[]
        for value,label in labels.items():
            prim=label if isinstance(label,str) else label.get('primPath',label.get('prim_path',''))
            if prim==path or prim.startswith(path+'/'):ids.append(int(value))
        visible=int(env._np.isin(pixels,ids).sum()) if ids else 0
        box=state['objects'][oid]['geometry']['world_aabb']
        distance=sum(max(box['min'][i]-pose['position'][i],0,pose['position'][i]-box['max'][i])**2 for i in (0,1))**.5
        evidence.append({'object_id':oid,'frame_id':env.observation_frame_id,'rendering_frame':deepcopy(stamp),
            'completed_render_sequence':sequence,
            'observed_at_ns':time.monotonic_ns(),'current_frame':True,'visible_pixels':visible,
            'distance_m':distance,'pose':deepcopy(pose),'method':'rendered_instance_pixels'})
    # Keep ID maps, object bindings and evidence out of the public observation.
    observation=env.observe()
    if frame.get('rgba') is not None:
        observation['images']['front']=frame['rgba'][...,:3]
    elif frame.get('rgb') is not None:
        observation['images']['front']=frame['rgb']
    else:
        raise RuntimeError('inspection segmentation has no corresponding RGB frame')
    observation['depth']=frame.get('distance_to_image_plane')
    return observation,evidence


def apply_mutation(env, prepared):
    oid=prepared['object_id']
    if env._held_object==oid:raise RuntimeError('cannot mutate a held object')
    before=runtime_state(env)['objects'][oid]['geometry']['world_aabb']
    target=prepared['geometry']['world_aabb']
    delta=[(target['min'][i]+target['max'][i]-before['min'][i]-before['max'][i])/2 for i in range(3)]
    position=env._get_object_world_position(oid)
    env._set_object_world_position(oid,[position[i]+delta[i] for i in range(3)])
    env._objects[oid]['room_id']=prepared['destination_room_id']
    env._objects[oid]['held']=False
    env._objects[oid]['placement_surface']='floor'
    env._refresh_vlm_navigation()
    env.render_once()
