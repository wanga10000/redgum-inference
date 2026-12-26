"""CPU-only checks for four-way admission, packet routing and fairness."""
from collections import deque
import io
from pathlib import Path
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import scheduler as module
from scheduler import Hint, Request, Scheduler, reserve, batch_policy


def job(n):
    return Request(([10], n-1, 0, 1, 0), False, ())


class Allocation(unittest.TestCase):
    def test_batch_policy(self):
        self.assertEqual(batch_policy(""), [])
        self.assertEqual(batch_policy("1 6 9 2 0.995 4.15"), [1, 6, 9, 2, .995, 4.15])
        for invalid in ["1 6 9 2", "x", "2 6 9 2 0.995 4.15", "0 4 6 2 nan 2", "1 6 9 2 0.995 inf"]:
            with self.assertRaises(ValueError):
                batch_policy(invalid)

    def test_boundaries(self):
        for n in (1, 2, 4):
            active = []
            for i in range(n):
                req = job(262144//n)
                self.assertTrue(reserve(req, active, 262144))
                self.assertEqual((req.slot, req.base), (i, i*req.extent))
                active.append(req)
            self.assertFalse(reserve(job(1), active, 262144))

    def test_larger_pool(self):
        active = []
        for i in range(4):
            req = job(131072)
            self.assertTrue(reserve(req, active, 524288))
            self.assertEqual(req.base, i*131072)
            active.append(req)
        self.assertFalse(reserve(job(128), active, 524288))

    def test_reverse_warm_order(self):
        hints = {i: Hint(i, i*512, 512, [11]*256 + [i]*64) for i in range(4)}
        active = []
        for i in [3, 0, 2, 1]:
            req = Request(([11]*256 + [i]*64 + [10], 64, 0, 1, 0), True, ())
            self.assertTrue(reserve(req, active, 2048, hints))
            self.assertEqual((req.slot, req.base), (i, i*512))
            active.append(req)
        self.assertFalse(hints)

    def test_branch_growth(self):
        active = []
        hints = {}
        for i in range(4):
            req = Request(([10+i]*7730, 32, 0, 1, i), True, ())
            self.assertTrue(reserve(req, active, 32768, hints))
            self.assertEqual(req.base, 8192*i)
            active.append(req)
        for req in active:
            hints[req.slot] = Hint(req.slot, req.base, req.extent, req.params[0])
        active.clear()
        for i in [1, 0, 3, 2]:
            req = Request(([10+i]*7796, 32, 0, 1, i), True, ())
            self.assertTrue(reserve(req, active, 32768, hints))
            self.assertEqual((req.base, req.slot), (8192*i, i))
            self.assertTrue(req.warm)
            active.append(req)
        self.assertFalse(hints)
        # A smaller branch retains the longer conversation.
        old = active.pop()
        hints[old.slot] = Hint(old.slot, old.base, old.extent, old.params[0])
        req = Request((old.params[0][:7700], 32, 0, 1, 2), True, ())
        self.assertTrue(reserve(req, active, 32768, hints))
        self.assertEqual(req.extent, old.extent)

    def test_large_previous_reservation_shrinks(self):
        active = []
        hints = {0: Hint(0, 0, 262144, [11]*4096)}
        for i in range(4):
            req = Request(([11+i]*4096, 61440, 0, 1, i), True, ())
            self.assertTrue(reserve(req, active, 262144, hints))
            self.assertEqual((req.base, req.extent), (65536*i, 65536))
            active.append(req)

    def test_retain_and_evict(self):
        hints = {0: Hint(0, 0, 512, [1]*512)}
        small = job(10)
        small.reuse = True
        self.assertTrue(reserve(small, [], 1024, hints))
        self.assertEqual((small.slot, small.base), (1, 512))
        self.assertIn(0, hints)
        large = job(1024)
        self.assertFalse(reserve(large, [small], 1024, hints))
        self.assertIn(0, hints)
        self.assertTrue(reserve(large, [], 1024, hints))
        self.assertFalse(hints)

    def test_replace_and_fragment(self):
        active = []
        for n in [100, 201, 300, 243]:
            req = job(n)
            self.assertTrue(reserve(req, active, 1024))
            active.append(req)
        active.pop(1)
        self.assertFalse(reserve(job(257), active, 1024))
        new = job(255)
        self.assertTrue(reserve(new, active, 1024))
        self.assertEqual((new.slot, new.base), (1, 128))


class Echo:
    """Fake a worker that can yield prefill, then stream groups or cancel."""
    def __init__(self):
        self.stdin = io.StringIO()
        self.steps = {}
        self.records = []
        self.first = threading.Event()
        self.release = threading.Event()
        self.pending = None
        self.grouped = []

    def readline(self):
        if self.grouped:
            return self.grouped.pop(0)
        if self.pending:
            line, self.pending = self.pending, None
            return line
        command = self.stdin.getvalue().splitlines()[-1].split()
        verb, slot = command[:2]
        self.records.append((verb, slot))
        if verb == "group":
            ids = command[3:]
            assert len(set(ids)) == int(slot) and len(ids) <= int(command[2]) <= 6
            for number in ids:
                token, pos = self.steps[number]
                self.steps[number] = token, pos+1
                if pos == 30:
                    self.grouped.extend([f"tokens {number} 1\n", "time .2 .4 0\n"])
                    del self.steps[number]
                else:
                    self.grouped.append(f"tokens {number} {token} {token}\n")
            return self.grouped.pop(0)
        if verb == "begin":
            self.first.set()
            if not self.release.wait(4):
                raise TimeoutError()
            self.steps[slot] = (int(command[11]), 0)
            return f"prefill {slot} 256\n"
        if verb == "cancel":
            del self.steps[slot]
            return f"cancelled {slot} 256\n"
        token, pos = self.steps[slot]
        self.steps[slot] = token, pos+1
        if pos == 30:
            self.pending = "time .2 .4 0\n"
            del self.steps[slot]
            return f"tokens {slot} 1\n"
        return f"tokens {slot} {token} {token}\n"


class Streams(unittest.TestCase):
    def test_long_prompts_finish_together(self):
        a, b = job(65536), job(65536)
        owner = SimpleNamespace(live=[a, b])
        a.sent = b.sent = True
        a.remaining, b.remaining = 15872, 15873
        self.assertEqual(Scheduler._chunk(owner, a), 15616)
        a.remaining = 256
        self.assertEqual(Scheduler._chunk(owner, b), 15616)
        a.count = 1
        self.assertEqual(Scheduler._chunk(owner, b), 4096)
        b.remaining = 4097
        self.assertEqual(Scheduler._chunk(owner, b), 2176)
        b.remaining = 6144
        self.assertEqual(Scheduler._chunk(owner, b), 3072)
        owner.live = [b]
        self.assertEqual(Scheduler._chunk(owner, b), 16384)

    def test_active_decoders_turn_between_prompt_slices(self):
        a, b, c, d = [job(16384) for _ in range(4)]
        c.count, d.count = 7, 2
        owner = SimpleNamespace(live=deque([b, c, d, a]), batch=4)
        Scheduler._yield_after_prompt(owner)
        self.assertEqual(list(owner.live), [c, d, b, a])
        owner.live.rotate(-1)
        self.assertEqual(Scheduler._batch(owner, c), [c, d])
        self.assertEqual(list(owner.live), [b, a, c, d])

    def test_burst_is_bounded(self):
        prompt, decoder = job(16000), job(900)
        prompt.remaining = 12288
        decoder.count = 7
        owner = Scheduler.__new__(Scheduler)
        owner.live = deque([decoder, prompt])
        owner.batch = 4
        owner._schedule_next(prompt, 4096)
        for _ in range(12):
            self.assertIs(owner.live[0], decoder)
            owner.live.rotate(-1)
            owner._schedule_next(decoder, 4096)
        self.assertIs(owner.live[0], prompt)
        self.assertEqual(owner.burst_left, 0)

    def test_read_priority_is_bounded(self):
        first, second, decoder = job(9000), job(9000), job(300)
        first.remaining = second.remaining = 7000
        first.sent = decoder.sent = True
        first.created, second.created = 1., 2.
        decoder.count = 1
        owner = Scheduler.__new__(Scheduler)
        owner.adaptive = True
        for _ in range(4):
            owner.live = deque([second, first, decoder])
            owner._prefer_started()
            self.assertIs(owner.live[0], first)
        owner.live = deque([second, first, decoder])
        owner._prefer_started()
        self.assertIs(owner.live[0], second)
        self.assertEqual(second.deferred, 0)
        owner.live = deque([second, first])
        owner._prefer_started()
        self.assertIs(owner.live[0], second)

    def test_expired_burst(self):
        decoder, prompt = job(64), job(65536)
        decoder.count = 4
        owner = Scheduler.__new__(Scheduler)
        owner.adaptive = True
        owner.live = deque([prompt, decoder])
        owner.burst_until = 0.
        owner.burst_left = 30
        owner._schedule_next(decoder, 4096)
        self.assertIs(owner.live[0], prompt)
        self.assertEqual(owner.burst_left, 0)

    def test_mixed_batch(self):
        first, second, third = job(64), job(64), job(64)
        second.params = ([20], 63, .7, .95, 22)
        first.count = second.count = third.count = 1
        owner = SimpleNamespace(live=deque([second, third, first]), batch=4)
        self.assertEqual(Scheduler._batch(owner, first), [first, second, third])

    def test_new_prefills_get_a_turn(self):
        first, second, third = job(32000), job(32000), job(32000)
        first.sent = True
        first.remaining = 10000
        self.assertTrue(reserve(first, [], 262144))
        owner = SimpleNamespace(live=deque([first]), waiting=deque([second, third]),
                                previous=first, priority_left=3, capacity=262144,
                                shutdown=False, hints={}, adaptive=False)
        self.assertIs(Scheduler._select(owner), second)
        owner.previous = second
        second.sent = True
        self.assertIs(Scheduler._select(owner), third)
        owner.previous = third
        third.sent = True
        self.assertIs(Scheduler._select(owner), first)

    def test_short_response_gets_one_extra_turn(self):
        first, second = job(16), job(64000)
        first.sent = True
        first.count = 1
        second.remaining = 64000
        owner = SimpleNamespace(live=deque([second, first]), waiting=deque(),
                                previous=first, priority_left=3, shutdown=False, adaptive=False)
        self.assertIs(Scheduler._select(owner), first)
        first.count += 1
        self.assertIs(Scheduler._select(owner), second)

    def test_disconnect_before_first_token(self):
        ipc = Echo()
        scheduler = Scheduler(ipc, ipc, 262144)
        self.addCleanup(scheduler.close)
        scheduler.pulse_seconds = .05
        def disconnect():
            raise BrokenPipeError()
        try:
            with self.assertRaises(BrokenPipeError):
                scheduler.generate(([42]*300, 128, 0., 1., 123), self.fail, True, (), disconnect)
        finally:
            ipc.release.set()
        # Fill the next turn to force the pending cancellation through IPC.
        count, reason, _ = scheduler.generate(([43]*300, 128, 0., 1., 0), lambda _: None, False, ())
        self.assertEqual((count, reason), (61, "stop"))
        self.assertIn(("cancel", "0"), ipc.records)
        self.assertFalse(ipc.steps)
        self.assertIsNone(scheduler.failure)

    def test_stopped_chat_is_remembered(self):
        for on in (True, False):
            with self.subTest(on=on), patch.object(module, "STOPPING", on):
                ipc = Echo()
                scheduler = Scheduler(ipc, ipc, 262144)
                self.addCleanup(scheduler.close)
                scheduler.pulse_seconds = .05
                def disconnect():
                    ipc.release.set()
                    raise BrokenPipeError()
                with self.assertRaises(BrokenPipeError):
                    scheduler.generate(([42]*600, 128, 0., 1., 0), self.fail, True, (), disconnect)
                # The next turn carries out the pending cancellation.
                scheduler.generate(([43]*300, 128, 0., 1., 0), lambda _: None, True, ())
                old = scheduler.hints.get(0)
                self.assertEqual(bool(old and old.ids == [42]*256 and old.extent == 256), on)

    def test_overlapping_output_and_cancel(self):
        self.overlap(1)

    def test_packed_output_and_cancel(self):
        self.overlap(4)

    def overlap(self, batch):
        ipc = Echo()
        scheduler = Scheduler(ipc, ipc, 262144)
        scheduler.batch = batch
        self.addCleanup(scheduler.close)
        results = [[], [], [], []]

        def request(i):
            def emit(token):
                if i==1:
                    raise BrokenPipeError()
                results[i].append(token)
            return scheduler.generate(([10+i]*300, 128, 0., 1., i), emit, False, ())

        with ThreadPoolExecutor(4) as pool:
            batches = [pool.submit(request, i) for i in range(4)]
            self.assertTrue(ipc.first.wait(2))
            with scheduler.wake:
                self.assertTrue(scheduler.wake.wait_for(lambda: len(scheduler.waiting)+len(scheduler.live)==4, 3))
            ipc.release.set()
            for i, future in enumerate(batches):
                if i == 1:
                    with self.assertRaises(BrokenPipeError):
                        future.result(timeout=4)
                else:
                    count, reason, timing = future.result(timeout=4)
                    self.assertEqual((count, reason, timing["cache_n"]), (61, "stop", 0))
                    self.assertEqual(results[i], [10+i]*60)
        self.assertEqual({s for verb,s in ipc.records[:6] if verb=="begin"}, {"0","1","2","3"})
        self.assertIn("cancel", [v for v,s in ipc.records])
        self.assertEqual(any(v=='group' for v,s in ipc.records), batch>1)
        self.assertFalse(ipc.steps)
        self.assertIsNone(scheduler.failure)
