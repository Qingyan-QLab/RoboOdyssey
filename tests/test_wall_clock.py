import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

from roboodyssey.runtime.wall_clock import WallClock


class WallClockTests(unittest.TestCase):
    def test_first_deadline_interrupts_a_blocked_worker(self):
        for scope in ('task', 'session', 'scene'):
            with self.subTest(scope=scope), tempfile.TemporaryDirectory() as temporary:
                worker = subprocess.run(
                    [sys.executable, '-c', """
import sys
import time
from roboodyssey.runtime.wall_clock import WallClock

output, first = sys.argv[1:]
with WallClock(output) as clock:
    for scope in ('scene', 'session', 'task'):
        clock.start(scope, scope + '-1', 0.2 if scope == first else 30)
    time.sleep(30)
""", temporary, scope], timeout=5,
                )
                self.assertEqual(worker.returncode, -signal.SIGKILL)
                status = json.loads((Path(temporary) / 'status.json').read_text())
                self.assertEqual(status['reason'], f'{scope}_wall_clock_limit')
                self.assertEqual(status['timeout']['id'], scope + '-1')

    def test_completed_task_disarms_its_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            status = Path(temporary) / 'status.json'
            with WallClock(temporary) as clock:
                clock.start('task', 'first', 0.05)
                clock.finish('task')
            self.assertFalse(status.exists())

    def test_evaluation_stops_blocked_task_and_keeps_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'run'
            worker = subprocess.run(
                [sys.executable, '-c', """
from pathlib import Path
import sys
import time

from roboodyssey.runtime.session_runner import SessionRunner
from roboodyssey.runtime.wall_clock import WallClock
from tests.test_contextual_requests import Agent, Env, fixture_v3, select_scenario, task, goal, write_dataset
from roboodyssey.scenes.dataset_loader import BenchmarkDataset

class BlockedAgent(Agent):
    def request(self, payload, on_wait=None):
        if payload['type'] == 'step':
            time.sleep(30)
        return super().request(payload, on_wait)

root = Path(sys.argv[1])
catalog, initial, plans = fixture_v3([task('ask', goal('book_red', 'answer', query='current_room'))])
write_dataset(root / 'archive', select_scenario(catalog, plans), catalog, initial)
dataset = BenchmarkDataset(root / 'archive')
scene = dataset.scene_ids()[0]
sessions = dataset.sessions(scene)
state = dataset.canonical_state(scene)
output = root / 'run'
with WallClock(output, task_timeout=0.5) as clock:
    clock.start_scene(scene, sessions)
    runner = SessionRunner(output, BlockedAgent(), wall_clock=clock)
    assert runner.max_steps == 400
    runner.run_scene(scene, sessions, state, lambda *_: Env(state))
""", temporary], timeout=8,
            )
            self.assertEqual(worker.returncode, -signal.SIGKILL)
            status = json.loads((output / 'status.json').read_text())
            self.assertEqual(status['reason'], 'task_wall_clock_limit')
            self.assertEqual(status['timeout']['budget_seconds'], 0.5)
            self.assertTrue(list(output.rglob('agent_io.jsonl')))
