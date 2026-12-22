import unittest
from roboodyssey.runtime.observations import ObservationClock
from roboodyssey.runtime.request_runner import FrameState


class FixedActionTests(unittest.TestCase):
    def test_grid(self):
        now = [10.]
        sampler = ObservationClock(clock=lambda: now[0], sleep=lambda _: self.fail("slept"))
        sampler.fixed_actions = True
        def sample():
            now[0] += 1.75 if sampler.frame_id % 2 else .002
            return {}, []
        sampler.set_source(sample)
        for i in range(200):
            self.assertIsNone(sampler.poll())
            frame = sampler.take()[0]['timing']
            self.assertEqual(frame['simulation_time_s'], i / 2)
            self.assertEqual(frame['missed_slots_total'], 0)
            self.assertAlmostEqual(frame['captured_monotonic_s'], now[0])
            with self.assertRaises(RuntimeError):
                sampler.take()
            sampler.commit_action()
            with self.assertRaises(RuntimeError):
                sampler.commit_action()
            if i == 80:
                sampler.set_source(None)
                now[0] += 25
                sampler.set_source(sample)

    def test_snapshot(self):
        world = {'object': [1]}
        snapshot = FrameState(lambda: world.copy(), True)
        snapshot()['object'][0] = 3
        self.assertEqual(snapshot()['object'], [1])
        self.assertEqual(snapshot.calls, 1)
        world['object'] = [2]
        self.assertEqual(FrameState(lambda: world, True)()['object'], [2])

    def test_capture_failure(self):
        sampler = ObservationClock()
        sampler.fixed_actions = True
        sampler.set_source(lambda: 1 / 0)
        with self.assertRaises(ZeroDivisionError):
            sampler.take()
        self.assertEqual(sampler.action_ticks, 0)
        self.assertEqual(sampler.frame_id, 0)


if __name__ == '__main__':
    unittest.main()
