"""Training only. Bind every executed prefix to its original frozen roster."""
import json
from pathlib import Path
from roboodyssey.artifacts import layout

MODE = 'session_prefix_v2'


def enabled(root, sequence_id):
    marker = Path(root).with_suffix('.prefix-v2')
    return (sequence_id.startswith('train261214_') and marker.is_file()
            and marker.read_text().strip() == sequence_id)


def check_session(roster, rows):
    ids = [r['task_id'] for r in rows]
    if (not ids or len(set(roster)) != len(roster) or ids != roster[:len(ids)]
            or any(r.get('success') is not True for r in rows[:-1])
            or (len(ids) < len(roster) and rows[-1]['success'] is True)):
        raise ValueError('invalid session failure boundary')
    for r in rows:
        if (r.get('interrupted') or
            not ((r.get('dispatched') is True and type(r['success']) is bool)
                 or (r.get('dispatched') is False and r['success'] is None
                     and r.get('reason_code') in ('already_satisfied','unavailable')))):
            raise ValueError('unresolved task outcome')
    return [r['task_id'] for r in rows if r['success'] is True]


def selection(root, manifest, summary, planned=None):
    roster = manifest['task_roster']
    total = sum(map(len, roster.values()))
    sessions = list(layout.iter_sessions(root))
    if (manifest.get('training_workflow') != MODE or not manifest['sequence_id'].startswith('train261214_')
            or manifest['execution'] != 'completed' or manifest['capture'] is not True
            or not 4 <= len(roster) <= 8 or not all(2 <= len(x) <= 5 for x in roster.values())
            or (planned is not None and total != planned)
            or len(sessions) != len(roster) or {s for _,s,_ in sessions} != set(roster)
            or summary['evaluation_valid'] is not True or summary['metrics_complete'] is not True):
        raise ValueError('incomplete multi-session run')
    selected, ends = {}, {}
    evaluated = attempted = 0
    useful = False
    for _, sid, directory in sessions:
        path = layout.session_file(directory,'request_outcomes.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        selected[sid] = check_session(roster[sid], rows)
        attempted += len(rows)
        evaluated += sum(r['dispatched'] is True for r in rows)
        last = rows[-1]
        ends[sid] = dict(attempted=len(rows), skipped=len(roster[sid])-len(rows),
                         stop='limit' if last['success'] is True else last.get('reason_code') or 'failed')
        if selected[sid]:
            with layout.session_file(directory,'action_changelog.jsonl').open() as actions:
                for line in actions:
                    row = json.loads(line)
                    action = row['action']
                    key = action.get('action') if isinstance(action,dict) else action
                    if row['task_id'] in selected[sid] and key and key != 'no_op':
                        useful = True
                        break
    count = sum(map(len,selected.values()))
    if (summary['tasks_total'] != attempted or summary['tasks_evaluated'] != evaluated
            or summary['tasks_excluded'] != attempted-evaluated or summary['tasks_with_metric'] != evaluated
            or (evaluated and abs(summary['task_success_rate'] - count/evaluated) > 1e-8)):
        raise ValueError('session totals do not match execution')
    return dict(selected_tasks=selected, session_ends=ends, planned_tasks=total,
                attempted_tasks=attempted, accepted_tasks=count, meaningful=useful,
                full_plan_success=count == total)


def retain(messages, selected):
    kept = []
    for message in messages:
        source = message['source']
        ids = selected[source['session_id']]
        if ids and (message.get('kind') == 'session_start' or source['task_id'] in ids):
            kept.append(message)
    actual = {(m['source']['session_id'],m['source']['task_id']) for m in kept if m['role']=='assistant'}
    if actual != {(s,t) for s,ids in selected.items() for t in ids}:
        raise ValueError('selected task has no training step')
    return kept
