"""Check that idle prefixes survive when there is room, without a worker."""
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"server"))
import scheduler
from scheduler import Request, WIDTH, idle_hint, reserve

CONTEXT = 262144  # the limit of one request, also in a 512K pool
USER = 128803


def restored(old, ids):
    """Tokens a checkpoint can restore: near the end, or before the first user marker."""
    same = next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), len(ids)))
    user = old.index(USER) if USER in old else 0
    return same if same >= len(old)-6*2048 else user if 2048 <= user <= same else 0


class Cards:
    """The range rules of Sequences::admit() and release_prefix()."""
    def __init__(self, pool):
        self.pool = pool
        self.slot = [dict(base=0, extent=0, ids=[]) for _ in range(WIDTH)]
        self.busy = set()

    def admit(self, job):
        ids = job.params[0]
        assert job.slot not in self.busy and job.base % 128 == 0 and job.extent % 128 == 0
        assert job.base+job.extent <= self.pool and len(ids)+job.params[1] <= job.extent <= CONTEXT
        for i, s in enumerate(self.slot):
            if i != job.slot and job.base < s["base"]+s["extent"] and s["base"] < job.base+job.extent:
                assert i not in self.busy, "active context overwritten"
                s.update(extent=0, ids=[])
        s = self.slot[job.slot]
        kept = job.reuse and s["base"] == job.base and s["extent"] <= job.extent
        reused = restored(s["ids"], ids) if kept else 0
        s.update(base=job.base, extent=job.extent, ids=ids)
        self.busy.add(job.slot)
        return len(ids)-reused

    def finish(self, job):
        self.busy.remove(job.slot)
        self.slot[job.slot]["extent"] = min(job.extent, (len(job.params[0])+job.count+127)//128*128)


class Placement(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(scheduler, "KEEP", True),
                  patch.object(scheduler.time, "monotonic", lambda: self.now)):
            p.start()
            self.addCleanup(p.stop)
        self.now, self.serial = 1000., 200000
        self.clear()

    def clear(self, pool=CONTEXT):
        self.cards, self.hints, self.live = Cards(pool), {}, []

    def text(self, n):
        self.serial += 1
        return [self.serial]*n

    def chat(self, system, n):
        return system+[USER]+self.text(n)

    def start(self, ids, limit, reuse=True):
        """Return the job and the tokens it has to read, or None if it waits."""
        job = Request((ids, limit, 0, 1, 0), reuse, ())
        if not reserve(job, self.live, self.cards.pool, self.hints):
            return None, None
        self.live.append(job)
        return job, self.cards.admit(job)

    def end(self, job, count=300):
        self.live.remove(job)
        assert count <= job.params[1]
        job.count = count
        self.cards.finish(job)
        if job.reuse and len(job.params[0]) >= 256:
            self.hints[job.slot] = idle_hint(job)

    def turn(self, ids, limit, count=300):
        job, read = self.start(ids, limit)
        self.end(job, count)
        return read

    def test_side_chat_beside_a_long_one(self):
        main = self.chat(self.text(20000), 160000)
        self.turn(main, 65536)
        self.turn(self.chat(self.text(3000), 7000), 8192)
        self.assertLess(self.turn(main+self.text(1500), 65536), 2000)

    def test_slow_agents_share_a_system_prompt(self):
        system = self.text(20000)
        main = self.chat(system, 100000)
        self.turn(main, 65536)
        for _ in range(3):
            job, _ = self.start(self.chat(system, 6000), 16384)
            self.now += 240
            self.end(job)
        self.assertLess(self.turn(main+self.text(1500), 65536), 2000)

    def test_time_alone_never_drops_a_prefix(self):
        for system in ([], self.text(20000)):
            for minutes in (1, 10, 60, 600):
                with self.subTest(shared=len(system), minutes=minutes):
                    self.clear()
                    main = self.chat(system, 150000-len(system))
                    self.turn(main, 65536)
                    self.now += 60*minutes
                    self.turn(self.chat(system, 6000), 8192)
                    self.now += 60*minutes
                    self.assertLess(self.turn(main+self.text(1500), 65536), 2000)

    def test_old_prefix_goes_first_when_full(self):
        old, new = self.chat([], 150000), self.chat([], 60000)
        self.turn(old, 8192)
        self.now += 3600
        self.turn(new, 8192)
        self.turn(self.chat([], 60000), 8192)
        self.assertLess(self.turn(new+self.text(500), 8192), 1000)

    def test_shorter_retry_keeps_the_prefix(self):
        main = self.chat(self.text(20000), 160000)
        self.turn(main, 65536)
        self.assertLess(self.turn(main[:174000]+self.text(300), 4096), 1000)

    def test_fifth_chat_replaces_the_oldest(self):
        chats = [self.chat(self.text(5000), 25000) for _ in range(5)]
        for ids in chats:
            self.turn(ids, 8192)
            self.now += 30
        for ids in chats[1:]:
            self.assertLess(self.turn(ids+self.text(500), 8192), 1000)

    def test_two_full_contexts_in_a_double_pool(self):
        self.clear(2*CONTEXT)
        first, second = self.chat([], 200000), self.chat([], 240000)
        self.turn(first, 32768)
        self.turn(second, 16384)
        self.assertLess(self.turn(first+self.text(500), 32768), 1000)
        self.assertLess(self.turn(second+self.text(500), 16384), 1000)

    def test_waits_only_for_active_contexts(self):
        first, _ = self.start(self.chat([], 150000), 8192)
        self.assertIsNone(self.start(self.chat([], 100000), 8192)[0])
        self.end(first)
        self.assertIsNotNone(self.start(self.chat([], 100000), 60000)[0])

    def test_short_question_keeps_the_longer_range(self):
        main = self.chat(self.text(4000), 3000)
        self.turn(main, 1024)
        before = self.hints[0].extent
        self.turn(main[:4001]+self.text(50), 512)
        self.assertGreaterEqual(self.hints[0].extent, before)

    def test_random_use(self):
        for seed in range(40):
            rand, chats = random.Random(seed), []
            pool = CONTEXT*(1+seed%2)
            self.clear(pool)
            system = self.text(5000)
            for _ in range(200):
                self.now += rand.expovariate(1/30)
                while self.live and rand.random() < .45:
                    job = rand.choice(self.live)
                    self.end(job, rand.randrange(1, min(1000, job.params[1])+1))
                if chats and rand.random() < .6:
                    ids = rand.choice(chats[-6:])
                    ids = ids[:rand.randrange(1, len(ids)+1)] if rand.random() < .2 else ids+self.text(rand.randrange(1, 4000))
                else:
                    ids = self.chat(system if rand.random() < .5 else [], rand.randrange(1, 90000))
                ids = ids[:CONTEXT-1]
                chats.append(ids)
                limit = min(rand.choice((1, 512, 8192, 65536)), CONTEXT-len(ids))
                job, _ = self.start(ids, limit, rand.random() < .9)
                if job is None:
                    # Waiting is right only if no gap between active ranges fits.
                    need, at = (len(ids)+limit+127)//128*128, 0
                    for x in sorted(self.live, key=lambda x: x.base):
                        self.assertTrue(len(self.live) == WIDTH or x.base-at < need)
                        at = x.base+x.extent
                    self.assertTrue(len(self.live) == WIDTH or pool-at < need)


if __name__ == "__main__":
    unittest.main()
