"""Execute the current contextual request contract against actual world state."""

from copy import deepcopy
import json
import uuid
import time
from pathlib import Path
from ..data.frozen import SequenceData
from roboodyssey.contracts.contextual import (
    normalize_state,
    instantiate_request_v3,
    execution_events_v3,
    prepare_mutation_v3,
    RuntimeContractError,
)
from ..evaluation.requests import evaluate_request, request_totals, SUCCESS_RULE_VERSION
from ..evaluation.navigation import GridDistance, OrderedRoute, NavigationVersions
from ..evaluation.task_metrics import evaluate_metrics, prepare_reference
from ..evaluation.transfer import TransferReference, collision_digest
from ..evaluation.dynamic_navigation import DynamicNavigation
from ..evaluation.native_navigation import NativeNavigation
from .environment import RequestEnvironment, RequestEnvironmentFactory
from .session_runner import _jsonable, _merge_memory
from .observations import capture_observation
from .request_events import RequestEvents, state_changes, source_context
from ..reporting.request_audit import write_request_audit
from ..artifacts.layout import read_json as read, write_json as write
from ..artifacts.layout import (
    create_session,
    session_file,
    compact_outcome,
    compact_history,
)


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


class FrameState:
    """Own one pre-action snapshot. Consumers always get independent copies."""
    def __init__(self, read, enabled):
        self.read = read
        self.enabled = enabled
        self.snapshot = None
        self.seconds = 0.0
        self.calls = 0

    def __call__(self):
        start = time.monotonic()
        if self.snapshot is None:
            value = self.read()
            self.calls += 1
            if self.enabled:
                self.snapshot = value
        if self.enabled:
            # Serialize only the internal normalized graph, never unpickle external data.
            import pickle
            if not hasattr(self, '_payload'):
                self._payload = pickle.dumps(self.snapshot, protocol=5)
            result = pickle.loads(self._payload)
        else:
            result = value
        self.seconds += time.monotonic() - start
        return result


def actual_state(env: RequestEnvironment, cache):
    raw = env.runtime_state_v5()
    owned = hasattr(env, '_frame_profile') and hasattr(env, 'step_without_observation')
    if not owned:
        raw = dict(raw)
    raw.setdefault("robot_pose", env.get_agent_pose())
    return normalize_state(cache, raw, owned=owned)


def public_observation(observation, cache, ledger):
    result = {
        k: deepcopy(observation[k])
        for k in ("images", "depth", "pose", "reset_applied", "timing")
        if k in observation
    }
    held = observation.get("held_object")
    result["holding_object"] = bool(held)
    if held and "objects/" + held in ledger:
        result["held_object_name"] = cache["names"]["objects"][held]["en"]
    feedback = observation.get("action_feedback")
    if isinstance(feedback, dict):
        result["action_feedback"] = {
            k: deepcopy(feedback[k])
            for k in (
                "success",
                "reason",
                "collision",
                "executed_distance",
                "requested_distance",
            )
            if k in feedback
        }
    return result


def resolve_action(action, cache, ledger):
    if not isinstance(action, dict):
        return action
    action = deepcopy(action)
    if action.get("object_id") or action.get("room_id"):
        return None
    if action.get("target"):
        query = str(action["target"]).strip().casefold().removeprefix("the ")
        matches = [
            oid
            for oid, n in cache.get("names", {}).get("objects", {}).items()
            if n["en"].casefold() == query and "objects/" + oid in ledger
        ]
        if len(matches) != 1:
            return None
        action["object_id"] = matches[0]
        action.pop("target")
    return action


def load_runtime_context(root, scene=None):
    from ..data import load_sequence
    return load_sequence(root, scene=scene).mutation_context()


def apply_boundary(env: RequestEnvironment, context, mutations, cache, history, output, events=None):
    for mutation in mutations:
        before = actual_state(env, cache)
        def edge(a,b):
            import math
            pose=env.get_agent_pose()
            def sweep(x,y):
                return env.native_navigation_edge(dict(before=dict(pose,position=x),after=dict(pose,position=y),action='move_forward'))
            if not sweep(a,b):
                return False
            if math.dist(a[:2],b[:2])>.55:
                count=math.ceil(math.dist(a[:2],b[:2])/.05)
                for i in range(1,count):
                    p=[v+(w-v)*i/count for v,w in zip(a,b)]
                    if not sweep(p,p):
                        return False
            return True
        def pickup_ok(point,obj):
            import math
            from ..scenes.isaac_env import AVATAR_INTERACTION
            chassis=env.chassis
            env._sync_chassis()
            actual=env.get_agent_pose()
            yaw=math.radians(actual['yaw_degrees'])
            position=[*point[:2],chassis.camera_z]
            return (chassis.pose_free(position,yaw) and
                    chassis.approach_free(position,obj['geometry']['world_aabb'],
                                          env._prim_paths.get(obj['object_id']),
                                          AVATAR_INTERACTION['pick_radius_m']))
        edge.pickup_ok=pickup_ok
        result = prepare_mutation_v3(context, mutation, cache, before, history,
            edge=edge if callable(getattr(env,'native_navigation_edge',None)) and getattr(env,'chassis',None) is not None else None)
        if result["status"] == "ready":
            if not hasattr(env, "apply_mutation_v5"):
                raise RuntimeContractError(
                    "environment has no verified v5 mutation method"
                )
            env.apply_mutation_v5(result)
            for link in result.get('validation',{}).get('swept_links',[]):
                pts=link['points']
                if not all(edge(a,a) and edge(b,b) and edge(a,b) and edge(b,a) for a,b in zip(pts,pts[1:])):
                    raise RuntimeContractError('post-mutation passage obstructed')
                link['post_verified']=True
                link['yaw_degrees']=env.get_agent_pose()['yaw_degrees']
            anchor=result.get('validation',{}).get('native_entry')
            if anchor:
                a,b=anchor['origin'],anchor['endpoint']
                if not (edge(a,a) and edge(b,b) and edge(a,b)):
                    raise RuntimeContractError('post-mutation native entry collision')
                anchor['post_verified']=True
            after = actual_state(env, cache)
            oid = result["object_id"]
            intended = result["geometry"]["world_aabb"]
            actual = after["objects"][oid]["geometry"]["world_aabb"]
            confirmed = after["objects"][oid]["room_id"] == result[
                "destination_room_id"
            ] and all(
                (
                    abs(a - b) <= 0.05
                    for side in ("min", "max")
                    for a, b in zip(actual[side], intended[side])
                )
            )
            result.update(
                confirmed=confirmed, actual_geometry=after["objects"][oid]["geometry"]
            )
            if not confirmed:
                result.update(
                    status="not_applied",
                    reason="actual mutation readback differs from requested placement",
                )
        after = actual_state(env, cache)
        record = {
            "planned": mutation,
            "result": result,
            "state_changes": state_changes(before, after),
        }
        append(session_file(output, "runtime_mutations.jsonl"), record)
        if events:
            events.emit(
                "mutation", sample=True, reason_code=result["status"], mutation=record
            )


def run_requests(runner, scene_id, sessions, canonical_state, env_factory: RequestEnvironmentFactory,
                 *, continuation=None, keep_environment=False):
    env = events = None
    history, ledger, memory = ([], {}, {})
    output, results, pending = (None, [], None)
    run_error = None
    resets = 0
    sequence_id = sessions[0].metadata["sequence_id"]
    from .session_prefix import enabled
    from . import visual_gate
    visual = runner.private_policy and sequence_id.startswith('train261214_')
    stop_at_failure = enabled(runner.output_root, sequence_id)
    sequence_context = {"sequence_id": sequence_id, "run_id": uuid.uuid4().hex}
    if any((s.metadata["sequence_id"] != sequence_id for s in sessions)):
        raise RuntimeContractError("cannot combine Sessions from different sequences")
    if continuation is not None:
        if (continuation['sequence_context']['sequence_id'] != sequence_id
                or continuation['scene_id'] != scene_id):
            raise RuntimeContractError('continuation belongs to another scene or sequence')
        history, ledger, memory = (deepcopy(continuation[k]) for k in ('history', 'ledger', 'memory'))
        sequence_context = deepcopy(continuation['sequence_context'])
    clock = runner.wall_clock
    try:
        first_session = sessions[0]
        env = env_factory(scene_id, deepcopy(canonical_state), first_session.session_id)
        paths = first_session.private_paths
        context = first_session.runtime_context
        if context is None:
            context = load_runtime_context(paths["dataset_root"], paths.get("scene_version_root"))
        for session in sessions:
            clock.start('session', session.session_id, clock.session_seconds(session))
            output = create_session(runner.output_root, scene_id, session.session_id)
            results, pending, resets = ([], None, 0)
            versions = None
            if hasattr(env, 'evaluation_navigation'):
                versions = NavigationVersions(output / 'navigation')
                versions.capture(env.evaluation_navigation())
            runner._current_output, runner._current_session_id = (
                output,
                session.session_id,
            )
            runner._agent_io = session_file(output, "agent_io.jsonl").open("w")
            paths = session.private_paths
            if session.metadata["runtime_contract"] != {
                "name": "contextual_requests",
                "version": 3,
            }:
                raise RuntimeContractError("unsupported request runtime contract")
            cache = read(paths["runtime_scene_cache"])
            truths, templates = (read(paths["ground_truth"]), read(paths["templates"]))
            if len(truths) != len(session.tasks) or len(templates) != len(
                session.tasks
            ):
                raise RuntimeContractError("task/GT/template count mismatch")
            events = RequestEvents(
                runner, env, output, scene_id, session.session_id,
                sequence_id=sequence_id,
            )
            if runner.transition_callback:
                runner.transition_callback()
            events.emit(
                "session_start",
                sample=True,
                instruction=session.metadata["context"],
                session_instruction=session.metadata["context"],
                runtime_contract=session.metadata["runtime_contract"],
            )
            apply_boundary(
                env, context, read(paths["mutations"]), cache, history, output, events
            )
            lifecycle = {
                "sequence_context": {
                    **sequence_context,
                    "reset_memory": continuation is None and session is sessions[0],
                }
            }
            response = runner._request(
                {
                    "type": "session_start",
                    "scene_id": scene_id,
                    "session_id": session.session_id,
                    "instruction": session.metadata["context"],
                    "scene_briefing": session.metadata.get("scene_briefing", []),
                    "time_context": session.metadata["time_context"],
                    "task_ids": [t["task_id"] for t in session.tasks],
                    "memory": memory,
                    **lifecycle,
                }
            )
            if continuation is None and session is sessions[0] and (
                response.get("sequence_reset_ack") != sequence_context["run_id"]
            ):
                raise RuntimeContractError(
                    "Agent must acknowledge fresh sequence memory, including external service state"
                )
            _merge_memory(memory, response)
            for public, truth, template in zip(session.tasks, truths, templates):
                before = actual_state(env, cache)
                navigation_task = any(g['goal_kind'] in {'visit','establish_place','revisit_place'}
                                      for g in truth['goals'])
                metric_reference, metric_grid = ({"status": "not_required"}, None)
                if navigation_task:
                    # Exclusions need the same saved obstacle proof as success.
                    metric_reference, metric_grid = prepare_reference(env, truth, output)
                repair = instantiate_request_v3(
                    public, truth, template, cache, before, history, ledger,
                    navigation=metric_grid,
                )
                record = repair["repair_record"]
                decision_id = f"{session.session_id}:{events.counter + 1:06d}"
                if repair["status"] == "ready" and not navigation_task:
                    metric_reference, metric_grid = prepare_reference(
                        env, repair["runtime_ground_truth"], output
                    )
                append(
                    session_file(output, "runtime_tasks.jsonl"),
                    {
                        "original": public,
                        "original_ground_truth": truth,
                        "repair": repair,
                        "state_before": before,
                        "source_context": source_context(template, history),
                        "metric_reference": metric_reference,
                        "success_rule_version": SUCCESS_RULE_VERSION,
                        "decision_event_id": decision_id,
                    },
                )
                events.emit(
                    "task_repair"
                    if record.get("changed") or record.get("conversions")
                    else "task_decision",
                    task_id=public["task_id"],
                    instruction=(repair.get("public_task") or public)["instruction"],
                    reason_code=repair["status"],
                    repair_record=record,
                )
                base = {
                    "success_rule_version": SUCCESS_RULE_VERSION,
                    "task_id": public["task_id"],
                    "task_type": public["task_type"],
                    "task_family": public["task_family"],
                    "capabilities": (repair.get("public_task") or public)[
                        "capabilities"
                    ],
                    "repair_status": repair["status"],
                }
                stop_reason, agent_status = (None, None)
                if repair["status"] != "ready":
                    if repair["status"] == "unavailable" and (
                        not record.get("failure_causes")
                    ):
                        raise RuntimeContractError(
                            "unavailable lacks failure causality"
                        )
                    result = {
                        **base,
                        "scored": False,
                        "dispatched": False,
                        "success": None,
                        "reason_code": repair["status"],
                        "failure_causes": record.get("failure_causes", []),
                        "repair_record": record,
                    }
                    new = execution_events_v3(
                        session.session_id,
                        public,
                        truth,
                        before,
                        before,
                        dispatched=False,
                        success=None,
                        reason_code=repair["status"],
                        repair_record=record,
                    )
                    after = before
                    events.emit(
                        "task_excluded",
                        task_id=public["task_id"],
                        instruction=public["instruction"],
                        reason_code=repair["status"],
                    )
                else:
                    task, gt = (repair["public_task"], repair["runtime_ground_truth"])
                    arrival_route = (OrderedRoute(metric_grid, [g for g in gt['goals']
                                     if g['goal_kind'] in {'visit','establish_place','revisit_place'}])
                                     if isinstance(metric_grid, GridDistance) else None)
                    dynamic_navigation = metric_grid if isinstance(metric_grid, NativeNavigation) else None
                    if dynamic_navigation is not None:
                        dynamic_navigation.goals = deepcopy(gt["goals"])
                        arrival_route = dynamic_navigation
                    from ..contracts.doors import cabinet_relation
                    if isinstance(metric_grid, GridDistance) and any(
                            g['success_criteria'].get('cabinet_action') or
                            (g['goal_kind'] in {'visit', 'establish_place'} and
                             cabinet_relation(before['objects'], g['target']['object_ids'][0])['cabinet_id'])
                            for g in gt['goals']):
                        dynamic_navigation = DynamicNavigation(metric_grid, gt['goals'])
                        arrival_route = dynamic_navigation
                    task_started = clock.start(
                        "task", task["task_id"], clock.options["task_timeout"]
                    )
                    request_seconds = action_seconds = 0.0
                    request_count = 0
                    env.set_task(task)
                    poses, actions, observations, answer = ([], [], [], None)
                    requirements = [goal['inspection_contract'] for goal in gt['goals']
                                    if goal.get('inspection_contract')]
                    if visual:
                        if any(g['goal_kind'] in visual_gate.NAV for g in gt['goals']) and not isinstance(dynamic_navigation, NativeNavigation):
                            raise RuntimeContractError('training navigation requires native visual evidence')
                        known = {r['object_id'] for r in requirements}
                        requirements.extend(dict(object_id=oid) for oid in visual_gate.targets(gt['goals']) if oid not in known)
                    capture = lambda: capture_observation(env)
                    if runner.private_policy and requirements:
                        capture = lambda: env.observe_with_evidence(requirements)
                    fast = getattr(runner.observations, 'fixed_actions', False)
                    runner._begin_observations(
                        task["task_id"],
                        capture,
                        lambda obs: public_observation(obs, cache, ledger),
                    )
                    if runner.observation_archive is not None:
                        runner._capture_context = lambda: {
                            'scene_id': scene_id, 'session_id': session.session_id,
                            'task_id': task['task_id'], 'state': frame_state(),
                            'camera_pose': env.get_camera_pose() if hasattr(env, 'get_camera_pose') else None,
                        }
                    stop_reason = "step_limit"
                    if fast and runner.private_policy:
                        # Only the internal history graph is serialized. History grows
                        # at task boundaries, after this loop. Isolate policy mutations.
                        import pickle
                        policy_type = type(getattr(runner.agent, 'policy', None))
                        needs_history = policy_type.__dict__.get('needs_full_history', True)
                        history_bytes = pickle.dumps(history if needs_history else [], protocol=5)
                    for step in range(runner.max_steps):
                        clock.check()
                        if (
                            runner.reset_requested_callback
                            and runner.reset_requested_callback()
                        ):
                            raise RuntimeContractError(
                                "operator reset requested; interrupt this continuous evaluation instead of silently altering state"
                            )
                        if step == 0:
                            events.emit(
                                "task_start",
                                sample=True,
                                task_id=task["task_id"],
                                instruction=task["instruction"],
                                task_type="long_horizon",
                            )
                        frame_started = time.monotonic()
                        if fast and hasattr(env, 'begin_frame_profile'):
                            env.begin_frame_profile()
                        frame_state = FrameState(lambda: actual_state(env, cache), fast)
                        observation, evidence = runner.observations.take(
                            runner.wait_callback
                        )
                        if step == 0:
                            pending = (session, task, gt, before, record)
                            ledger = repair["name_ledger"]
                        checks = None
                        if visual:
                            checks = visual_gate.assess(gt['goals'], frame_state(), evidence, observation.get('depth'))
                        observations.extend(evidence)
                        poses.append(deepcopy(env.get_agent_pose()))
                        if isinstance(dynamic_navigation, NativeNavigation):
                            dynamic_navigation.capture(env)
                        events.emit(
                            "agent_request",
                            task_id=task["task_id"],
                            instruction=task["instruction"],
                            step=step,
                        )
                        request_started = time.monotonic()
                        context_started = time.monotonic()
                        if runner.private_policy:
                            runner._set_policy_context(
                                scene_id=scene_id, session_id=session.session_id,
                                task=deepcopy(task), ground_truth=deepcopy(gt),
                                state=frame_state(), history=(pickle.loads(history_bytes)
                                    if fast else deepcopy(history)),
                                cache=deepcopy(cache), ledger=deepcopy(ledger),
                                poses=deepcopy(poses), actions=deepcopy(actions),
                                observations=deepcopy(observations),
                                feedback=deepcopy(actions[-1]['result']) if actions else None,
                                reference=metric_grid, metric_reference=deepcopy(metric_reference),
                                navigation_history=dynamic_navigation,
                                **({'visual_training': deepcopy(checks), 'route_probe': visual_gate.route_probe(env, frame_state(), gt['goals'])} if visual else {}),
                                raw_public_observation=public_observation(observation, cache, ledger),
                                navigation_snapshot=deepcopy(env.evaluation_navigation())
                                if hasattr(env, 'evaluation_navigation') else None,
                            )
                        context_finished = time.monotonic()
                        response = runner._request(
                            {
                                "type": "step",
                                "scene_id": scene_id,
                                "session_id": session.session_id,
                                "task_id": task["task_id"],
                                "task_type": "long_horizon",
                                "instruction": task["instruction"],
                                "capabilities": task["capabilities"],
                                "name_introductions": task.get(
                                    "name_introductions", []
                                ),
                                "response_mode": task["response_mode"],
                                "current_time": task["issued_at"],
                                "depends_on": task["depends_on"],
                                "observation": (public_observation(observation, cache, ledger)
                                                if fast and runner.private_policy else
                                                _jsonable(public_observation(observation, cache, ledger))),
                                "memory": memory,
                                "sequence_context": sequence_context,
                                "allowed_actions": [
                                    "no_op",
                                    "move_forward",
                                    "move_backward",
                                    "move_left",
                                    "move_right",
                                    "turn_left",
                                    "turn_right",
                                    "look_up",
                                    "look_down",
                                ]
                                if any(
                                    (g["goal_kind"] == "answer" for g in gt["goals"])
                                )
                                else None,
                            }
                        )
                        clock.check()
                        request_elapsed = time.monotonic() - request_started
                        request_seconds += request_elapsed
                        request_count += 1
                        observations.extend(runner._consumed_stream_evidence())
                        _merge_memory(memory, response)
                        agent_status = response.get("agent_status", "ok")
                        if agent_status == "unsupported":
                            stop_reason = response.get(
                                "reason_code", "unsupported_capability"
                            )
                            events.emit(
                                "agent_unsupported",
                                task_id=task["task_id"],
                                reason_code=stop_reason,
                                instruction=task["instruction"],
                            )
                            break
                        answer = response.get("answer")
                        action = response.get("action", "no_op")
                        name = (
                            action if isinstance(action, str) else action.get("action")
                        )
                        pose = deepcopy(env.get_agent_pose())
                        action_before = frame_state()
                        collision_before = (
                            collision_digest(env.evaluation_navigation())
                            if isinstance(metric_grid, TransferReference) or (navigation_task and metric_grid is not None)
                            else None
                        )
                        forbidden = any(
                            (g["goal_kind"] == "answer" for g in gt["goals"])
                        ) and name in {"pick", "place", "open", "close", "reset"}
                        resolved = resolve_action(action, cache, ledger)
                        terminated = truncated = False
                        action_started = time.monotonic()
                        rejection = visual_gate.guard(name, resolved, checks) if visual else None
                        clearance = None
                        if visual and not rejection and resolved is not None and not forbidden:
                            clearance = visual_gate.carry_check(env, name, resolved, action_before)
                            if clearance is not None and not clearance['clear']:
                                rejection = 'held_object_path_blocked'
                        if rejection:
                            info = dict(success=False, reason=rejection)
                        elif forbidden:
                            info = {
                                "success": False,
                                "reason": "question_action_not_allowed",
                            }
                        elif resolved is None:
                            info = {
                                "success": False,
                                "reason": "use_an_introduced_object_name",
                            }
                        else:
                            clock.check()
                            if clearance and name == 'pick':
                                resolved = dict(resolved, _training_lift=clearance['lift_waypoints'])
                            _, _, terminated, truncated, info = env.step(resolved)
                        action_elapsed = time.monotonic() - action_started
                        action_seconds += action_elapsed
                        if fast:
                            runner.observations.commit_action()
                        reset_executed = (
                            name == "reset"
                            and (not forbidden)
                            and (resolved is not None)
                        )
                        if reset_executed:
                            resets += 1
                        state_started = time.monotonic()
                        state = actual_state(env, cache)
                        state_finished = time.monotonic()
                        event = {
                            "task_id": task["task_id"],
                            "task_step": step,
                            "action": action,
                            "before": pose,
                            "after": deepcopy(env.get_agent_pose()),
                            **({'carry_clearance_v1': clearance} if clearance else {}),
                            "result": _jsonable(info),
                            **({'visual_training_v1': checks} if visual else {}),
                            "action_source": response.get("action_source", "agent"),
                            "observation_frame_id": runner._response_frame_id,
                            "request_seconds": request_elapsed,
                            "action_seconds": action_elapsed,
                            "state_changes": state_changes(action_before, state),
                        }
                        if collision_before is not None:
                            prefix = 'navigation' if navigation_task else 'transfer'
                            event[prefix+'_collision_before_sha256'] = collision_before
                            event[prefix+'_collision_after_sha256'] = collision_digest(env.evaluation_navigation())
                        if versions is not None:
                            event['navigation_version_before'] = deepcopy(versions.current)
                            changed_door = (name in {'open', 'close'} and info.get('success')
                                            and info.get('reason') in {'opened', 'closed'})
                            event['navigation_version_after'] = versions.capture(
                                env.evaluation_navigation(), force=changed_door)
                        if (dynamic_navigation is not None and not isinstance(dynamic_navigation, NativeNavigation) and name in {'open', 'close'}
                                and info.get('success') and info.get('reason') in {'opened', 'closed'}):
                            metric_grid = GridDistance(**env.evaluation_arrival(gt['goals']))
                            dynamic_navigation.append(len(actions), metric_grid)
                        if isinstance(dynamic_navigation, NativeNavigation):
                            dynamic_navigation.capture(env)
                        actions.append(event)
                        poses.append(event["after"])
                        event["event_id"] = (
                            f"{session.session_id}:{events.counter + 1:06d}"
                        )
                        if isinstance(dynamic_navigation, NativeNavigation):
                            dynamic_navigation.record_edge(env, event)
                        append(session_file(output, "action_changelog.jsonl"), event)
                        events.emit(
                            "reset" if reset_executed else "step",
                            sample=True,
                            instruction=task["instruction"],
                            step=step,
                            answer=answer,
                            reset_count=resets,
                            **{k: v for k, v in event.items() if k != "event_id"},
                        )
                        evaluated = evaluate_request(
                            gt, state, poses, actions, observations, answer, navigation=arrival_route
                        )
                        if fast:
                            finished = time.monotonic()
                            timing = observation['timing']
                            runner._audit_observation(
                                'kinematic_profile', frame_id=timing['frame_id'],
                                capture_s=timing['capture_seconds'],
                                archive_and_setup_s=request_started - timing['captured_monotonic_s'],
                                request_s=request_elapsed,
                                nested_context_s=context_finished - context_started,
                                nested_archive_submit_s=getattr(runner, '_archive_submit_s', 0.),
                                before_action_s=action_started - request_started - request_elapsed,
                                action_s=action_elapsed,
                                after_action_s=state_started - action_started - action_elapsed,
                                state_s=state_finished - state_started,
                                audit_and_evaluation_s=finished - state_finished,
                                total_s=finished - frame_started,
                                nested_pre_state_s=frame_state.seconds,
                                pre_state_reads=frame_state.calls,
                                nested_isaac=env.end_frame_profile()
                                if hasattr(env, 'end_frame_profile') else {})
                        if evaluated["success"]:
                            stop_reason = "success"
                            break
                        if response.get("done") or terminated or truncated:
                            stop_reason = (
                                "agent_done"
                                if response.get("done")
                                else "environment_truncated"
                                if truncated
                                else "environment_terminated"
                            )
                            break
                        if runner.step_delay and step + 1 < runner.max_steps:
                            runner._pause()
                    runner._end_observations()
                    task_finished = clock.finish("task")
                    after = actual_state(env, cache)
                    evaluated = evaluate_request(
                        gt, after, poses, actions, observations, answer, navigation=arrival_route
                    )
                    result = {
                        **base,
                        "scored": True,
                        "dispatched": True,
                        "success": evaluated["success"]
                        and agent_status != "unsupported",
                        "reason_code": stop_reason,
                        "agent_status": agent_status,
                        "steps": len(actions),
                        "prediction": answer,
                        "goal_results": evaluated["goals"],
                    }
                    result["task_timing"] = {
                        "started_monotonic_s": task_started,
                        "finished_monotonic_s": task_finished,
                        "request_count": request_count,
                        "agent_wait_seconds": request_seconds,
                        "action_seconds": action_seconds,
                    }
                    result["task_timing"]["elapsed_seconds"] = (
                        result["task_timing"]["finished_monotonic_s"] - task_started
                    )
                    if dynamic_navigation is not None:
                        metric_reference = dynamic_navigation.save(output, task['task_id'])
                    result["evaluation"] = evaluate_metrics(
                        gt,
                        before,
                        after,
                        poses,
                        actions,
                        result,
                        reference=metric_reference,
                        grid=dynamic_navigation or metric_grid,
                        timing=result["task_timing"],
                    )
                    evidence = {e["goal_id"]: e for e in evaluated["goals"]}
                    new = execution_events_v3(
                        session.session_id,
                        task,
                        gt,
                        before,
                        after,
                        dispatched=True,
                        success=result["success"],
                        goal_evidence=evidence,
                    )
                if repair["status"] != "ready":
                    result["evaluation"] = evaluate_metrics(
                        None, before, after, [], [], result, reference=metric_reference
                    )
                history.extend(new)
                for event in new:
                    append(
                        session_file(output, "runtime_history.jsonl"),
                        compact_history(event),
                    )
                results.append(compact_outcome(result))
                append(
                    session_file(output, "request_outcomes.jsonl"),
                    {
                        **compact_outcome(result),
                        "state_changes": state_changes(before, after),
                    },
                )
                pending = None
                events.emit(
                    "task_complete",
                    task_id=public["task_id"],
                    instruction=(repair.get("public_task") or public)["instruction"],
                    success=result["success"],
                    answer=result.get("prediction"),
                    reason_code=result.get("reason_code"),
                    reset_count=resets,
                )
                totals = request_totals(results)
                write(
                    session_file(output, "metrics.json"),
                    {
                        "schema_version": 1,
                        "scene_id": scene_id,
                        "session_id": session.session_id,
                        "run_status": "running",
                        **totals,
                        "reset_count": resets,
                        "task_results": results,
                    },
                )
                if stop_at_failure and result['success'] is not True:
                    break
            events.emit("session_complete", reason_code="completed")
            events.close("completed")
            events = None
            write(
                session_file(output, "metrics.json"),
                {
                    "schema_version": 1,
                    "scene_id": scene_id,
                    "session_id": session.session_id,
                    "run_status": "completed",
                    **totals,
                    "reset_count": resets,
                    "task_results": results,
                },
            )
            write(session_file(output, "name_ledger.json"), ledger)
            runner._agent_io.close()
            runner._agent_io = None
            clock.finish("session")
    except BaseException as exc:
        run_error = exc
        if output:
            append(
                session_file(output, "integration_errors.jsonl"),
                {"error": str(exc), "type": type(exc).__name__},
            )
            if events:
                try:
                    events.emit(
                        "integration_error",
                        reason_code=type(exc).__name__,
                        error=str(exc),
                    )
                except Exception as event_error:
                    append(
                        session_file(output, "integration_errors.jsonl"),
                        {"error": str(event_error), "phase": "error_event"},
                    )
            if pending:
                session, task, gt, before, record = pending
                try:
                    after = actual_state(env, cache)
                    append(
                        session_file(output, "request_outcomes.jsonl"),
                        {
                            "task_id": task["task_id"],
                            "interrupted": True,
                            "success": None,
                            "reason_code": "integration_error",
                            "state_changes": state_changes(before, after),
                        },
                    )
                except Exception as history_error:
                    append(
                        session_file(output, "integration_errors.jsonl"),
                        {"error": str(history_error), "phase": "interrupted_state"},
                    )
            write(
                session_file(output, "metrics.json"),
                {
                    "schema_version": 1,
                    "scene_id": scene_id,
                    "run_status": "error",
                    "evaluation_valid": False,
                    "task_score": None,
                    "error": str(exc),
                    "reset_count": resets,
                    "task_results": results,
                },
            )
        raise
    finally:
        cleanup_errors = []
        for cleanup in (
            runner._end_observations,
            lambda: (
                events.close("interrupted" if run_error else "completed")
                if events
                else None
            ),
            lambda: runner._agent_io.close() if runner._agent_io else None,
            lambda: env.close() if env and not keep_environment else None,
            lambda: write_request_audit(runner.output_root) if output and runner.write_reports else None,
        ):
            try:
                cleanup()
            except Exception as exc:
                cleanup_errors.append(exc)
                if output:
                    append(
                        session_file(output, "integration_errors.jsonl"),
                        {"error": str(exc), "phase": "cleanup"},
                    )
        runner._agent_io = None
        runner._current_output = runner._current_session_id = None
        if cleanup_errors and (not run_error):
            write(
                session_file(output, "metrics.json"),
                {
                    "run_status": "error",
                    "evaluation_valid": False,
                    "task_score": None,
                    "error": str(cleanup_errors[0]),
                    "task_results": results,
                },
            )
            raise cleanup_errors[0]

    return deepcopy(dict(scene_id=scene_id, sequence_context=sequence_context,
                         history=history, ledger=ledger, memory=memory))

# visual_training_v1
