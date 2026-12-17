"""Private training evidence. Never expose instance IDs to the public agent."""
import math

MIN_PIXELS = 32
MAX_YAW = 25.0
NAV = {'visit', 'establish_place', 'revisit_place'}


def targets(goals):
    return list(dict.fromkeys(g['target']['object_ids'][0] for g in goals
                              if g['goal_kind'] in NAV | {'transfer'}))


def assess(goals, state, evidence, depth):
    pose = state['robot_pose']
    x, y, z = pose['position']
    checks = []
    for goal in goals:
        kind = goal['goal_kind']
        if kind not in NAV | {'transfer'}:
            continue
        oid = goal['target']['object_ids'][0]
        fixed = kind == 'revisit_place'
        geometry = goal['fixed_target_geometry'] if fixed else state['objects'][oid]['geometry']
        box = geometry['world_aabb']
        center = [(lo + hi) / 2 for lo, hi in zip(box['min'], box['max'])]
        dx, dy, dz = center[0]-x, center[1]-y, center[2]-z
        yaw = math.remainder(math.degrees(math.atan2(dy, dx))-pose['yaw_degrees'], 360)
        pitch = max(-80., min(80., math.degrees(math.atan2(dz, math.hypot(dx, dy)))))
        error = pitch - pose.get('pitch_degrees', 0.)
        sample = next((e for e in evidence if e.get('object_id') == oid
                       and e.get('current_frame') is True and e.get('pose') == pose
                       and e.get('completed_render_sequence') is not None
                       and e.get('method') == 'rendered_instance_pixels'), {})
        pixels = sample.get('visible_pixels', 0)
        visible = pixels >= MIN_PIXELS
        if fixed:
            # The former location can be empty. Check the ray to its original center.
            import numpy as np
            visible = False
            if depth is not None and abs(yaw) <= 2 and abs(error) <= 2:
                d = np.asarray(depth).squeeze()
                if d.ndim == 2:
                    i, j = (v//2 for v in d.shape)
                    patch = d[i-2:i+3, j-2:j+3]
                    visible = bool(np.count_nonzero(np.isfinite(patch) &
                                   (patch >= math.hypot(dx, dy, dz)-0.10)) >= 13)
        checks.append(dict(object_id=oid, center=center, yaw_error=yaw, pitch_error=error,
                           visible_pixels=pixels, render=sample.get('completed_render_sequence'),
                           fixed=fixed, ok=visible and abs(yaw) <= MAX_YAW and abs(error) <= 8))
    return checks


def guard(name, resolved, checks):
    if name == 'move_backward':
        return 'training_reverse_forbidden'
    if name.startswith('move_'):
        if name != 'move_forward':
            return 'training_forward_only'
        distance = resolved.get('distance') if isinstance(resolved, dict) else None
        if distance is not None and (not isinstance(distance, (int, float)) or
                                     not math.isfinite(distance) or distance < 0):
            return 'training_invalid_forward_distance'
    if name in ('pick', 'open', 'close'):
        oid = resolved.get('object_id') if isinstance(resolved, dict) else None
        matches = [c for c in checks if c['object_id'] == oid and not c['fixed']]
        if (matches or name == 'pick') and not any(c['ok'] for c in matches):
            return 'training_target_not_visible'

# Carry clearance v1. The avatar changes the prim translation only.
def swept_boxes(start, end, half, arc=None):
    import numpy as np
    a,b,h = (np.asarray(v, dtype=float) for v in (start,end,half))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (a,b,h)) or min(h)<=0:
        raise ValueError('invalid carry geometry')
    pivot, angle = arc if arc is not None else (a,0.)
    radius = math.dist(a[:2],pivot[:2])
    length = radius*abs(angle) if arc else math.dist(a,b)
    if arc is None:
        yield (a+b)/2, h+np.abs(b-a)/2
        return
    n = max(1, math.ceil(length/.035), math.ceil(abs(angle)/.05))
    pad = radius*(1-math.cos(angle/(2*n)))
    previous = a
    for i in range(1,n+1):
        if arc:
            theta = angle*i/n
            c,s = math.cos(theta),math.sin(theta)
            x,y = a[:2]-pivot[:2]
            point = np.array([pivot[0]+c*x-s*y,pivot[1]+s*x+c*y,a[2]])
        else:
            point = a+(b-a)*i/n
        yield (previous+point)/2, h+np.abs(point-previous)/2+[pad,pad,0.]
        previous = point


def carry_check(env, name, action, state, *, trial=None):
    oid = state.get('held_object')
    if name == 'pick':
        oid = action.get('object_id') if isinstance(action,dict) else None
    if trial is not None:
        oid, start, end = trial
    if not oid:
        return None
    import numpy as np
    import carb
    from omni.physx import get_physx_scene_query_interface
    from ..scenes.isaac_env import AVATAR_INTERACTION
    cmd = action if isinstance(action,dict) else {}
    pos = np.asarray(env._agent_position,dtype=float)
    yaw = env._yaw
    if trial is not None:
        pos = np.array([start[0],start[1],pos[2]],float)
        yaw = start[2]
    forward = np.array([math.cos(yaw),math.sin(yaw),0.])
    path = str(env._prim_paths[oid]).rstrip('/')
    box = state['objects'][oid]['geometry']['world_aabb']
    lo,hi = [np.asarray(box[k],float) for k in ('min','max')]
    center,half = (lo+hi)/2,(hi-lo)/2
    origin = np.asarray(env._get_object_world_position(oid),float)
    offset = center-origin
    if trial is not None and name != 'pick':
        x,y,z = AVATAR_INTERACTION['held_offset']
        center = pos+x*forward+np.array([-forward[1]*y,forward[0]*y,z])+offset
    arc = None
    target = center
    if name == 'carry':
        if math.dist(start[:2],end[:2]) > 1e-8:
            target = center+np.array([end[0]-start[0],end[1]-start[1],0.])
        else:
            arc = (pos+offset,math.remainder(end[2]-start[2],math.tau))
    if name=='pick':
        x,y,z = AVATAR_INTERACTION['held_offset']
        target = pos+x*forward+np.array([-forward[1]*y,forward[0]*y,z])+offset
    elif name=='place':
        point = pos+forward*AVATAR_INTERACTION['place_offset_m']
        point[2] = env._floor_height+max(.025,half[2])
        target = point+offset
    elif name=='move_forward':
        target = center+forward*min(float(cmd.get('distance',env.config.move_step)),env.config.max_move_distance)
    elif name in ('turn_left','turn_right'):
        limit = env.config.max_turn_degrees
        delta = max(-limit,min(limit,float(cmd.get('angle_degrees',env.config.turn_step_degrees))))
        arc = (pos+offset,math.radians(delta)*(1 if name=='turn_left' else -1))
    query = get_physx_scene_query_interface()
    hits = []
    def report(hit):
        other = str(hit.collision)
        if other != path and not other.startswith(path+'/'):
            hits.append(other)
            return False
        return True

    legs = [target]
    support = ''
    if name == 'pick':
        legs = lift_path(center, target)
        sid = state['objects'][oid].get('support_object_id')
        if sid and sid != oid:
            support = str(env._prim_paths.get(sid, '')).rstrip('/')
    previous = center
    index = 0
    contacts = set()
    for phase, end in enumerate(legs):
        for mid, extent in swept_boxes(previous, end, half, arc):
            if name == 'place':
                extent[2] -= min(.0005, extent[2]*.1)
            def probe(m, h):
                hits.clear()
                query.overlap_box(carb.Float3(*map(float,h)), carb.Float3(*map(float,m)),
                                  carb.Float4(0,0,0,1), report, False)
                return hits[0] if hits else None
            obstacle = probe(mid, extent)
            if obstacle and support and index == 0 and name == 'pick' and (
                    obstacle == support or obstacle.startswith(support+'/')):
                # Only release existing bottom contact on the first upward sweep.
                initial = probe(center, half)
                if initial == obstacle and half[2] > .001:
                    trim = np.array([0.,0.,.0005])
                    obstacle = probe(mid+trim, extent-trim)
                    if not obstacle:
                        # Check the bottom strip separately for any other collider.
                        def outside_support(hit):
                            other = str(hit.collision)
                            if not any(other == p or other.startswith(p+'/') for p in (path,support)):
                                contacts.add(other)
                            return True
                        query.overlap_box(carb.Float3(*map(float,extent)),carb.Float3(*map(float,mid)),
                                          carb.Float4(0,0,0,1),outside_support,False)
                        obstacle = next(iter(contacts), None)
            if obstacle:
                return dict(object_id=oid,clear=False,segment=index,phase=phase,obstacle=obstacle)
            index += 1
        previous = end
    result = dict(object_id=oid,clear=True,segments=index)
    if name == 'pick':
        result['lift_waypoints'] = [(point-offset).tolist() for point in legs]
    return result


def lift_path(center, target):
    top = max(center[2]+.08, target[2])
    up, across = center.copy(), target.copy()
    up[2] = across[2] = top
    return [up, across] + ([target] if top > target[2] else [])


def route_probe(env, state, goals):
    def probe(kind, a, b):
        oid = goals[0]['target']['object_ids'][0]
        return carry_check(env, kind, {}, state, trial=(oid,a,b))['clear']
    return probe
