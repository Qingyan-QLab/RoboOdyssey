"""Wall-clock budgets and an out-of-process watchdog for blocked runtime calls."""

import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

DEFAULT_MAX_STEPS = 400
DEFAULT_WALL_CLOCK = {
    'task_timeout': 300.0,
    'session_overhead': 120.0,
    'scene_overhead': 600.0,
}


class WallClock:
    def __init__(self, output, **options):
        self.options = DEFAULT_WALL_CLOCK | options
        if any(not math.isfinite(value) or value <= 0 for value in self.options.values()):
            raise ValueError("wall-clock settings must be positive finite seconds")
        self.output = Path(output).resolve()
        self.deadlines = {}
        self.agent_pid = None
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), str(os.getpid()), str(self.output)],
            stdin=subprocess.PIPE, start_new_session=True,
        )
        return self

    def __exit__(self, *_):
        self.deadlines.clear()
        self._publish()
        self.process.stdin.close()
        self.process.wait()

    def _publish(self, sent=None):
        if self.process is not None:
            payload = {
                'deadlines': list(self.deadlines.values()),
                'agent_pid': self.agent_pid,
                'sent_monotonic_s': time.monotonic() if sent is None else sent,
            }
            self.process.stdin.write(json.dumps(payload, ensure_ascii=True).encode() + b'\n')
            self.process.stdin.flush()

    def set_agent(self, pid):
        self.agent_pid = pid
        self._publish()

    def start(self, scope, identifier, seconds):
        started = time.monotonic()
        self.deadlines[scope] = {
            'scope': scope, 'id': identifier, 'budget_seconds': seconds,
            'deadline_monotonic_s': started + seconds,
        }
        self._publish()
        return started

    def check(self):
        if any(time.monotonic() >= item['deadline_monotonic_s'] for item in self.deadlines.values()):
            # The watchdog owns timeout reporting and process termination.
            self.process.wait()
            raise TimeoutError('wall-clock watchdog stopped unexpectedly')

    def finish(self, scope):
        finished = time.monotonic()
        self.deadlines.pop(scope, None)
        self._publish(finished)
        return finished

    def session_seconds(self, session):
        return len(session.tasks) * self.options['task_timeout'] + self.options['session_overhead']

    def start_scene(self, scene_id, sessions):
        self.start('scene', scene_id, sum(map(self.session_seconds, sessions)) + self.options['scene_overhead'])


def _kill_agent(pid):
    if pid is not None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _timeout(worker_pid, output, first, state):
    from datetime import datetime, timezone

    try:
        os.kill(worker_pid, signal.SIGSTOP)
    except ProcessLookupError:
        _kill_agent(state['agent_pid'])
        return
    try:
        _kill_agent(state['agent_pid'])
        status_path = output / 'status.json'
        try:
            status = json.loads(status_path.read_text())
        except (OSError, ValueError):
            status = {'schema_version': 1}
        status.update(
            phase='interrupted', execution='timed_out', summary='incomplete',
            cleanup='process_termination_requested', reason=f"{first['scope']}_wall_clock_limit",
            timeout={**first, 'observed_monotonic_s': time.monotonic(),
                     'active': state['deadlines']},
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        temporary = output / '.wall-clock-status.tmp'
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(status_path)
    finally:
        try:
            os.kill(worker_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _watch(worker_pid, output):
    pending = b''
    state = {'deadlines': [], 'agent_pid': None}
    first = None
    while True:
        remaining = None if first is None else max(0.0, first['deadline_monotonic_s'] - time.monotonic())
        if not select.select([sys.stdin], [], [], remaining)[0]:
            _timeout(worker_pid, output, first, state)
            return
        chunk = os.read(sys.stdin.fileno(), 65536)
        if not chunk:
            _kill_agent(state['agent_pid'])
            return
        pending += chunk
        while b'\n' in pending:
            line, pending = pending.split(b'\n', 1)
            incoming = json.loads(line)
            # A late completion cannot erase an expired deadline.
            if first is not None and incoming['sent_monotonic_s'] >= first['deadline_monotonic_s']:
                state['agent_pid'] = incoming['agent_pid']
                _timeout(worker_pid, output, first, state)
                return
            state = incoming
            first = min(state['deadlines'], key=lambda item: item['deadline_monotonic_s'], default=None)


if __name__ == '__main__':
    _watch(int(sys.argv[1]), Path(sys.argv[2]))
