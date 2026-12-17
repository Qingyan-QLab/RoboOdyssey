"""Frozen-data runtime helpers. Adapted from MIT-licensed sources; see LICENSE."""
from __future__ import annotations

from copy import deepcopy

from .references import RepairUnavailable

from .state import geometry



def history_event(binding, oid, history):
    matches = [e for e in history if all(e.get(k) == binding[k] for k in ('session_id','task_id','goal_id'))
               and e.get('object_id') == oid]
    if len(matches) != 1:
        raise RepairUnavailable('unavailable', 'bound original request evidence is missing or ambiguous',
                                code='history_record_missing' if not matches else 'history_record_ambiguous', dependency=binding)
    event = matches[0]
    if event.get('dispatched') is not True:
        raise RepairUnavailable('unavailable', 'bound request was not dispatched', code='source_not_dispatched',dependency=binding)
    for key in ('before','after'):
        if oid not in event.get(key, {}).get('objects', {}):
            raise RepairUnavailable('unavailable', 'bound actual request snapshot is missing', code='history_snapshot_missing',dependency=binding)
    return event



def prepare_mutation(initial, mutation, state, history, *, edge=None):
    """Revalidate a planned move in real state. Caller applies returned geometry.

    Never reuse a stale planned placement. Held/absent targets or an unavailable
    check are explicitly skipped; the following QA is repaired against real state.
    """
    from .placement import floor_placement
    from .raster import derive_navigation
    from .navigation import validate_connectivity
    change=mutation['changes'][0];oid=change['object_id'];destination=change['relation_after']['room_id']
    try:
        obj=deepcopy(state['objects'].get(oid))
        if oid not in initial.engine.pick_ids:
            raise ValueError('mutation target is not an approved movable object')
        if obj is None or obj.get('held') or obj.get('room_id')==destination:
            raise ValueError('target absent, held, or already in the planned destination')
        if not any(e.get('object_id')==oid and e.get('dispatched') is True and e.get('after',{}).get('objects',{}).get(oid) for e in history):
            raise ValueError('no actual earlier request experience for mutation target')
        if mutation.get('inspection_binding'):
            history_event(mutation['inspection_binding'], oid, history)
        entities=[]
        for source in state['objects'].values():
            entity=deepcopy(source);entity['geometry']=geometry(source);entities.append(entity)
        obj=next(e for e in entities if e['object_id']==oid)
        room=next(r for r in initial.engine.rooms if r['room_id']==destination)
        nav=derive_navigation(initial.engine.rooms,entities,resolution=initial.engine.navigation['resolution'],
            robot_radius=initial.engine.navigation['robot_radius'],environment_setup=initial.engine.navigation.get('environment_setup'))
        nav['scene_id']=initial.metadata['scene']['scene_id']
        if initial.engine.navigation.get('robot_profile') is not None:
            nav['robot_profile'] = deepcopy(initial.engine.navigation['robot_profile'])
        pose=state.get('robot_pose',{}).get('position')
        if not pose:raise ValueError('actual robot pose required for a safe mutation approach')
        start=tuple(int((pose[i]-nav['origin_xy'][i])/nav['resolution']) for i in (0,1))
        anchor=None
        x,y=start
        if not (0<=y<len(nav['static_occupancy']) and 0<=x<len(nav['static_occupancy'][y])):
            raise ValueError('actual pose outside navigation grid')
        if edge and (nav['static_occupancy'][y][x] or nav['dynamic_occupancy'][y][x]):
            from .navigation import cell_world
            import math
            if not edge(pose,pose):
                raise ValueError('native start collision')
            n=math.ceil(2.0/nav['resolution'])
            options=[]
            for j in range(max(0,y-n),min(len(nav['static_occupancy']),y+n+1)):
                for i in range(max(0,x-n),min(len(nav['static_occupancy'][j]),x+n+1)):
                    if nav['static_occupancy'][j][i] or nav['dynamic_occupancy'][j][i]:continue
                    point=cell_world(nav,(i,j))[:2]+[pose[2]]
                    dist=math.dist(point,pose)
                    if dist<=2.0:options.append((dist,(i,j),point))
            # Try alternate proven entries if the closest opens into an isolated pocket.
            # Cover different directions and connected regions before
            # spending more queries along the same blocked ray.
            sectors={}
            for item in sorted(options):
                _,_,pt=item
                sector=int(math.floor(math.atan2(pt[1]-pose[1],pt[0]-pose[0])*16/math.pi))
                sectors.setdefault(sector,[]).append(item)
            anchor_options=[item for rank in range(10) for item in sorted(
                group[rank] for group in sectors.values() if len(group)>rank)]
        else:
            anchor_options=[(0,start,pose)]
        failures=[]
        from .navigation import navigation_components, _parents_from_goal
        required={r['room_id'] for r in initial.engine.rooms if r.get('navigable',True)}
        def components(grid):
            return [required.intersection(c['room_ids']) for c in navigation_components(grid)]
        original=components(nav)
        def access(grid,origin):
            return {grid['room_ids'][label-1] for x,y in _parents_from_goal(grid,origin)
                    if (label:=int(grid['room_labels'][y][x]))>0}
        from ..scenes.isaac_env import AVATAR_INTERACTION
        import math
        bounds = obj['geometry']['world_aabb']
        pivot = obj.get('interaction_position') or [(a+b)/2 for a,b in zip(bounds['min'],bounds['max'])]
        def pickup_ok(pt):
            if math.dist(pt[:2],pivot[:2]) > AVATAR_INTERACTION['pick_radius_m']:
                return False
            return not getattr(edge,'pickup_ok',None) or edge.pickup_ok(pt,obj)
        seen_regions=set()
        for dist,cell,point in anchor_options:
            if dist and not (edge(point,point) and edge(pose,point)):
                continue
            nav.pop('_swept_links',None)
            if cell in seen_regions:
                continue
            proof=[]
            if edge:
                from .swept import connect
                proof=connect(nav,cell,{obj['room_id'],destination},pose,edge)
            needed=access(nav,cell)|{destination}
            def grid_ok(grid):
                x,y=cell
                if grid['static_occupancy'][y][x] or grid['dynamic_occupancy'][y][x]:
                    return False
                if not needed <= access(grid,cell):
                    return False
                current_groups=components(grid)
                return all(any(group <= nxt for nxt in current_groups) for group in original)
            def corridor_clear(box):
                radius=nav['robot_radius']
                paths=[link['points'] for link in proof]
                if dist:
                    paths.append([pose,point])
                return all(not all(max(a[i],b[i])+radius>=box['min'][i]
                                   and min(a[i],b[i])-radius<=box['max'][i] for i in (0,1))
                           for path in paths for a,b in zip(path,path[1:]))
            try:
                placement=floor_placement(obj,room,entities,initial.engine.rooms,nav,start=cell,grid_ok=grid_ok,pickup_ok=pickup_ok,candidate_ok=corridor_clear if dist or proof else None)
            except ValueError as err:
                if 'pickup object is not reachable' in str(err):
                    seen_regions.update(_parents_from_goal(nav,cell))
                failures.append(err)
                if len(failures)>=8:break
                continue
            start=cell
            if dist:anchor=dict(origin=list(pose),endpoint=point,distance_m=dist)
            break
        else:
            if failures:raise failures[-1]
            raise ValueError('no certified entry among sampled candidates within 2 m')
        if failures and len(failures)>=8:raise failures[-1]
        if anchor:
            box=placement['entity']['geometry']['world_aabb']
            radius=nav['robot_radius']
            if all(max(pose[i],point[i])+radius>=box['min'][i] and min(pose[i],point[i])-radius<=box['max'][i] for i in (0,1)):
                raise ValueError('placement overlaps entry corridor')
            placement['validation']['native_entry']=anchor
        if proof:
            placement['validation']['swept_links']=proof
        final_nav = placement['navigation']
        x, y = start
        if (not 0 <= y < len(final_nav['static_occupancy']) or not 0 <= x < len(final_nav['static_occupancy'][y])
                or final_nav['static_occupancy'][y][x] or final_nav['dynamic_occupancy'][y][x]):
            raise ValueError('mutation would obstruct the actual robot pose')
        from .navigation import navigation_components, _parents_from_goal
        required={r['room_id'] for r in initial.engine.rooms if r.get('navigable',True)}
        def groups(grid):
            return [required.intersection(c['room_ids']) for c in navigation_components(grid)]
        def reachable(grid):
            return {grid['room_ids'][label-1] for x,y in _parents_from_goal(grid,start)
                    if (label:=int(grid['room_labels'][y][x]))>0}
        old, new = groups(nav), groups(final_nav)
        if any(not any(group <= candidate for candidate in new) for group in old):
            raise ValueError('mutation lost existing room connectivity')
        prior, current = reachable(nav), reachable(final_nav)
        if not prior <= current or destination not in current:
            raise ValueError('mutation lost robot access or destination unreachable')
        placement['validation_delta'] = dict(before=sorted(prior),after=sorted(current))
        return {'status':'ready','object_id':oid,'destination_room_id':destination,
                'geometry':placement['entity']['geometry'],'validation':placement['validation'],'connectivity':placement['validation_delta']}
    except (ValueError,KeyError,StopIteration) as exc:
        return {'status':'skipped','object_id':oid,'reason':str(exc)}
