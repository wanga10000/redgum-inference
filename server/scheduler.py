"""Single writer for the worker protocol. HTTP clients never own a GPU turn."""
from array import array
from collections import deque
from dataclasses import dataclass, field, replace
import math
import os
import queue
import threading
import time

from wanga import enabled, speed

WIDTH = 4
ALIGNMENT = 128
KEEP = enabled(7)
PARKING = enabled(13)
SHARING = KEEP and enabled(15)
STOPPING = enabled(16)
SPACING = speed(9)
IMAGE = 129264
HOLD_SECONDS = 90.
GROWTH = 8192       # Room for the next turn of an idle chat, on top of its last reservation.
COPY = 4096         # A copied start has no checkpoints and takes another place.
HALF_LIFE = 300.    # Seconds until an idle chat counts half, once the pool is full.


class Busy(RuntimeError):
    """A request prevents or ends the parked state."""


@dataclass(eq=False)
class Request:
    params: tuple
    reuse: bool
    images: tuple
    replies: queue.Queue = field(default_factory=lambda: queue.Queue(16))
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)
    slot: int = -1
    copy: tuple = ()    # Slot of the idle chat to copy first, and whether that one is given up.
    left: object = None # Hint for the chat that stays in the slot when the client stops.
    base: int = 0
    sent: bool = False
    retained: int = 0
    warm: bool = False
    count: int = 0
    remaining: int = 0
    admitted: float = 0.
    deferred: int = 0
    times: list = field(default_factory=list)

    @property
    def extent(self):
        n = len(self.params[0])+self.params[1]
        return max(self.retained, (n+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT)


@dataclass
class Hint:
    slot: int
    base: int
    extent: int
    ids: list
    room: int = 0
    ended: float = 0.

    def score(self, job):
        # Only a placement hint. Worker checks exact IDs, image identity,
        # marks and output budget before touching cached positions.
        a, b = self.ids, job.params[0]
        limit = min(len(a), len(b))
        if limit < 128 or a[:128] != b[:128]:
            return 0
        lo, hi = 128, limit + 1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if a[lo:mid] == b[lo:mid]:
                lo = mid
            else:
                hi = mid
        return lo

    def continues(self, job, same):
        """Whether the request still contains the end of this chat, so it replaces it."""
        if same >= len(self.ids)-8:
            return True
        # Image tokens can become text. The last tokens open the reply and change.
        old, ids = (array('i', (x for x in v if x != IMAGE)) for v in (self.ids, job.params[0]))
        return len(old) >= 72 and old[-72:-8].tobytes() in ids.tobytes()


def reserve(job, active, capacity, hints=None):
    """Prefer an idle matching prefix. Never displace live rows."""
    if KEEP and hints is not None:
        return reserve_cheapest(job, active, capacity, hints)
    free = set(range(WIDTH)) - {x.slot for x in active}
    if not free or job.extent > capacity:
        return False

    def overlap(base, other):
        return base < other.base+other.extent and other.base < base+job.extent

    def candidates(occupied):
        # Allow cached conversations to grow without relocating their
        # neighbours. Try the exact fit next if alignment would block one.
        ends = sorted(x.base+x.extent for x in occupied)
        if job.reuse and job.extent >= 2048:
            yield 0
            yield from ((x+4095)//4096*4096 for x in ends)
        yield 0
        yield from ends

    def place(base, slot):
        if base+job.extent > capacity or any(overlap(base, x) for x in active):
            return False
        job.slot, job.base = slot, base
        job.remaining = len(job.params[0])
        job.admitted = time.monotonic()
        if hints is not None:
            for key, old in list(hints.items()):
                if key == slot or overlap(base, old):
                    del hints[key]
        return True

    if hints and job.reuse:
        ranked = sorted(((h.score(job), h) for h in hints.values() if h.slot in free),
                        key=lambda pair: -pair[0])
        for score, old in ranked:
            if not score:
                break
            # A shorter branch may need to restore an earlier, longer turn.
            job.retained = min(old.extent, (job.extent+4095)//4096*4096)
            if place(old.base, old.slot):
                job.warm = score >= 2048 and len(job.params[0])-score <= 150
                return True
            job.retained = 0
        # An unrelated chat can use a free gap while retaining warm clients.
        vacant = free - set(hints)
        if vacant:
            for base in candidates([*active, *hints.values()]):
                if not any(overlap(base, h) for h in hints.values()) and place(base, min(vacant)):
                    return True
    for base in candidates(active):
        if place(base, min(free)):
            return True
    return False


def reserve_cheapest(job, active, capacity, hints):
    """Take the place that costs the fewest tokens, read now or lost by idle chats."""
    def overlap(base, extent, other):
        return base < other.base+other.extent and other.base < base+extent

    job.retained = 0
    size, need, now = len(job.params[0]), job.extent, time.monotonic()
    idle = list(hints.values())
    starts = {0, *(x.base+x.extent for x in [*active, *idle]), *(h.base+h.room for h in idle)}
    # Leave room for the next turns of running chats, unless the pool is getting full.
    gap = capacity//32
    if SPACING and job.reuse and need+sum(x.extent+gap for x in active) <= capacity//WIDTH*(len(active)+1):
        starts.update(x.base+x.extent+gap for x in active)
    scores = {h.slot: h.score(job) for h in idle} if job.reuse else {}
    shared = [h for h in idle if SHARING and scores.get(h.slot, 0) >= 2048]
    best = max(shared, key=lambda h: scores[h.slot], default=None)
    places = []
    for slot in set(range(WIDTH)) - {x.slot for x in active}:
        old = hints.get(slot)
        for base in starts | ({old.base} if old else set()):
            same = scores.get(slot, 0) if old and base == old.base else 0
            # The worker drops a history that is longer than the new range.
            retained = old.extent if same else 0
            if SPACING and retained > need+GROWTH:
                retained = same = 0     # Back to an early part of a long chat. Read it again.
            extent = max(need, retained)
            if base+extent <= capacity and not any(overlap(base, extent, x) for x in active):
                lost = [h for h in idle if h.slot == slot or overlap(base, extent, h)]
                copied = best and best not in lost and scores[best.slot] > same
                if copied:
                    same = scores[best.slot]
                places.append((base, slot, retained, same, lost, copied))
    if not places:
        return False
    replaced = best if best and best.continues(job, scores[best.slot]) else None
    # Age matters only when every place destroys something.
    full = all(lost for *_, lost, _ in places)

    def cost(place):
        base, slot, _, same, lost, copied = place
        loss = sum(h.extent/(1+(now-h.ended)/HALF_LIFE if full else 1) for h in lost if h is not replaced)
        if not copied and not (replaced and replaced.slot == slot):
            loss -= same    # Shared tokens are not lost either.
        return size-same+loss+(COPY if copied else 0), -base, slot

    job.base, job.slot, job.retained, same, lost, copied = min(places, key=cost)
    job.copy = (best.slot, best is replaced) if copied else ()
    source = best if copied else hints[job.slot] if same else None
    job.left = source and replace(source, slot=job.slot, base=job.base, extent=min(source.extent, job.extent))
    job.remaining = size
    job.admitted = now
    job.warm = not copied and same >= 2048 and size-same <= 150
    for h in idle:
        if h in lost or h is replaced:
            del hints[h.slot]
    return True


def idle_hint(job):
    """Record the tokens in use, not the whole reservation."""
    used = (len(job.params[0])+job.count+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT
    return Hint(job.slot, job.base, max(used, job.retained), job.params[0], job.extent+GROWTH, time.monotonic())


def batch_policy(text):
    fields = text.split()
    if not fields:
        return []
    if len(fields) != 6:
        raise ValueError("expected six batch settings")
    pipeline, first, second, limit = map(int, fields[:4])
    decay, gain = map(float, fields[4:])
    if (pipeline not in (0, 1) or not 0 <= first <= 36 or not 0 <= second <= 36 or not 0 <= limit <= 2
            or not .9 <= decay <= .999999 or not 0 <= gain <= 100 or not math.isfinite(gain)):
        raise ValueError("invalid batch settings")
    return [pipeline, first, second, limit, decay, gain]


class Scheduler:
    # Two failed writes can be needed to detect a closed TCP peer.
    # Probe twice within the usual duration of one 16K cold slice.
    pulse_seconds = 2.
    adaptive = False
    burst_until = None

    def __init__(self, proc, reader, capacity):
        self.batch = int(os.getenv("REDGUM_BATCH_CLIENTS", "4"))
        self.rows = int(os.getenv("REDGUM_BATCH_ROWS", "0"))
        if not 1 <= self.batch <= WIDTH or not 0 <= self.rows <= 6:
            raise ValueError("invalid batch parameters")
        self.policy = batch_policy(os.getenv("REDGUM_BATCH_POLICY", ""))
        self.adaptive = os.getenv("REDGUM_ADAPTIVE") == "1"
        self.profiling = os.getenv("REDGUM_PROFILE_TIME") == "1"
        self.writer = proc.stdin
        self.reader = reader
        self.capacity = capacity
        self.waiting = deque()
        self.live = deque()
        self.hints = {}
        self.priority_left = WIDTH-1
        self.previous = None
        self.burst_left = 0
        self.wake = threading.Condition()
        self.shutdown = False
        self.failure = None
        self.power = "ready"    # Also parking, parked or loading.
        self.wanted = None
        self.hold_until = 0.
        self.last_active = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="redgum-scheduler", daemon=True)
        self.thread.start()

    def close(self):
        with self.wake:
            self.shutdown = True
            self.wake.notify_all()
        self.thread.join(timeout=5)

    def generate(self, request, emit, reuse, images, pulse=None):
        job = Request(request, reuse, images)
        with self.wake:
            if self.shutdown:
                raise RuntimeError("worker unavailable")
            if len(self.waiting)+len(self.live) >= WIDTH:
                raise RuntimeError("worker at capacity")
            self.waiting.append(job)
            self.wake.notify_all()
        try:
            while True:
                try:
                    packet = job.replies.get(timeout=self.pulse_seconds)
                except queue.Empty:
                    if self.shutdown:
                        raise RuntimeError("worker unavailable") from self.failure
                    if pulse:
                        pulse()
                    continue
                with self.wake:
                    self.wake.notify_all()
                tokens, result = packet
                for token in tokens:
                    if token != 1:
                        emit(token)
                if result:
                    return result
        finally:
            job.cancel.set()
            with self.wake:
                self.last_active = time.monotonic()
                self.wake.notify_all()

    # time.monotonic() stands still while the machine sleeps, so idle time
    # and holds count only the time awake.
    def status(self):
        with self.wake:
            active = len(self.waiting)+len(self.live)
            idle = 0. if active else round(time.monotonic()-self.last_active, 1)
            return {"power": self.power, "active": active, "idle_seconds": idle}

    def set_power(self, target, hold=False):
        """Reach "parked" or "ready". A held park queues new requests until
        it is ended here, or for HOLD_SECONDS. Otherwise a request ends it."""
        with self.wake:
            if target == "parked" and (self.waiting or self.live):
                raise Busy("worker has active requests")
            self.hold_until = time.monotonic()+HOLD_SECONDS if hold else 0.
            self.wanted = None if self.power == target else target
            self.wake.notify_all()
            self.wake.wait_for(lambda: self.shutdown or self.wanted != target)
            if self.shutdown:
                raise RuntimeError("worker unavailable") from self.failure
            if self.power != target:
                raise Busy("interrupted by another request")

    def _serving(self):
        """Carry out a power change. True once requests may run. Holds the lock."""
        if self.power == "ready":
            if self.wanted != "parked":
                return True
            if self.waiting or self.live:
                self.wanted = None
                self.wake.notify_all()
                return True
            command, self.power, goal = "park", "parking", "parked"
        else:
            self.waiting = deque(x for x in self.waiting if not x.cancel.is_set())
            if self.wanted != "ready" and (not self.waiting or time.monotonic() < self.hold_until):
                self.wake.wait(1.)
                return False
            command, self.power, goal = "unpark", "loading", "ready"
        # Let clients queue up and read the status in the meantime.
        self.wake.release()
        try:
            print(command, file=self.writer, flush=True)
            answer = self._read()
        finally:
            self.wake.acquire()
        if answer != [goal]:
            raise RuntimeError("power state mismatch")
        self.power = goal
        self.last_active = time.monotonic()
        if self.wanted == goal:
            self.wanted = None
        self.wake.notify_all()
        return False

    def _run(self):
        try:
            while True:
                with self.wake:
                    job = self._select()
                    if job is None:
                        return
                    # Decode in bounded groups. Let cold requests consume the
                    # full prompt chunk when no stream needs a decode turn.
                    chunk = self._chunk(job)
                    group = self._batch(job)
                    self._schedule_next(job, chunk)
                    measure = self.adaptive and self.burst_left and not job.count
                    if measure:
                        started = time.monotonic()
                    self.previous = job
                if len(group) > 1:
                    print("group", len(group), max(len(group), self.rows), *(x.slot for x in group), *self.policy,
                          file=self.writer, flush=True)
                    replies = [self._reply(x, self._read()) for x in group]
                else:
                    replies = [self._turn(job, chunk)]
                if measure:
                    now = time.monotonic()
                    if job.count or replies[0][0]:
                        self.burst_left = 0
                    else:
                        # Bound the share by both elapsed time and rounds.
                        self.burst_until = now + min(1.0, (now-started)*.18)
                        self.burst_left = 31
                with self.wake:
                    for x, (finished, packet) in zip(group, replies):
                        if finished:
                            self.live.remove(x)
                            if self.previous is x:
                                self.previous = None
                            if packet and x.reuse and len(x.params[0]) >= 256:
                                self.hints[x.slot] = idle_hint(x) if KEEP else Hint(x.slot, x.base, x.extent, x.params[0])
                        if packet is not None:
                            x.replies.put_nowait(packet)
                        elif finished and STOPPING and x.left:
                            self.hints[x.slot] = x.left
        except Exception as error:
            with self.wake:
                self.shutdown = True
                self.failure = error
                self.wake.notify_all()
            raise

    def _schedule_next(self, job, chunk):
        # Do not feed a long prompt every time the other clients receive
        # one token. By default give them at most twelve group turns
        # before the next large slice. Newly arrived warm turns retain
        # their own priority. The burst cannot renew on decode turns.
        if not job.count and not job.warm and job.remaining >= 256:
            self.burst_left = 11 if job.remaining > chunk and any(x.count for x in self.live) else 0
            self._yield_after_prompt()
        elif job.count and self.burst_left:
            if self.adaptive and self.burst_until is not None and time.monotonic() >= self.burst_until:
                self.burst_left = 0
            else:
                self.burst_left -= 1
                self._yield_after_prompt()

    def _yield_after_prompt(self):
        # A large prompt slice can take seconds. Let existing streams emit
        # a group before another prompt slice, preserving order within both
        # sets. The current slice is already selected and cannot be displaced.
        decoders = [x for x in self.live if x.count]
        if decoders:
            self.live = deque(decoders + [x for x in self.live if not x.count])

    def _chunk(self, job):
        if any(x.count for x in self.live if x is not job):
            # Routed weight uploads dominate short cold slices. On the
            # reference machine four 1K slices take almost three times
            # as long as one 4K slice. Balance a short final remainder.
            if 4096 < job.remaining < 8192:
                return (job.remaining+255)//256*128
            return 4096
        # Similar long prompts can finish together. If one starts decoding
        # now, its peers pay for many small prompt launches and it sees
        # long gaps. Finish the bulk of each before any final short tail.
        if (job.sent and 4096 <= job.remaining <= 16384 and
                any(x is not job and x.sent and
                    (0 < x.remaining < 384 or abs(x.remaining-job.remaining) <= 1024)
                    for x in self.live)):
            return (job.remaining-256)//ALIGNMENT*ALIGNMENT
        return 16384

    def _batch(self, job):
        def eligible(x):
            return x.count and not x.cancel.is_set() and not x.replies.full()
        group = [job]
        if self.batch > 1 and eligible(job):
            # Only group adjacent decode turns. A waiting prefill
            # or cancellation keeps its place in the rotation.
            while len(group) < min(self.batch, len(self.live)) and eligible(self.live[0]):
                group.append(self.live[0])
                self.live.rotate(-1)
            if len(group) == len(self.live):
                # Rotate the first claim on any spare draft rows.
                self.live.rotate(-1)
        return group

    def _prefer_started(self):
        # When decoders are active, advance an older long prompt toward
        # its first token. No prompt at the front can be bypassed more
        # than four times. Equal cold starts keep their large, fair slices.
        if not self.live or not any(x.count for x in self.live):
            return
        head = self.live[0]
        if head.count or head.cancel.is_set() or head.remaining <= 4096:
            return
        if head.deferred < 4:
            older = [x for x in self.live if not x.count and x.sent and x.created < head.created
                     and not x.cancel.is_set() and not x.replies.full()]
            if older:
                pick = min(older, key=lambda x: x.created)
                head.deferred += 1
                self.live.remove(pick)
                self.live.appendleft(pick)
        self.live[0].deferred = 0

    def _select(self):
        while not self.shutdown:
            if PARKING and not self._serving():
                continue
            # FIFO admission prevents indefinite starvation of large jobs.
            while self.waiting:
                job = self.waiting[0]
                if job.cancel.is_set():
                    self.waiting.popleft()
                    continue
                if not reserve(job, self.live, self.capacity, self.hints):
                    break
                self.live.append(self.waiting.popleft())
                if job.copy:
                    self._copy(job)
            # New requests can arrive during the first long prefill.
            # Do not give the only previously active client a second
            # long slice just because it was alone at the last rotation.
            prev = self.previous
            if len(self.live)>1 and self.live[0] is prev and not prev.count:
                self.live.rotate(-1)
            # A burst of small cached turns should not wait for a draft
            # group from the first arrival. Bound priority even if hints
            # are stale and the worker has to prefill a larger suffix.
            if self.priority_left:
                warm = next((x for x in self.live if x.warm and not x.sent), None)
                if (not warm and self.adaptive and
                        any(not x.count and x.remaining > 4096 for x in self.live)):
                    warm = next((x for x in self.live if not x.sent and x.remaining <= 150), None)
                if warm:
                    self.live.remove(warm)
                    self.live.append(warm)
                    self.priority_left -= 1
                    return warm
            self.priority_left = WIDTH-1
            # Give an interactive, short answer one chance to finish
            # before a long prompt monopolises the next turn.
            if (prev in self.live and prev.count == 1 and prev.params[1] <= 32 and
                    not prev.replies.full() and any(x.remaining > 256 and not x.count for x in self.live)):
                self.live.remove(prev)
                self.live.append(prev)
                return prev
            if self.adaptive:
                self._prefer_started()
            for _ in range(len(self.live)):
                job = self.live[0]
                self.live.rotate(-1)
                if job.cancel.is_set() or not job.replies.full():
                    return job
            self.wake.wait()
        return None

    def _read(self):
        line = self.reader.readline()
        if not line:
            raise RuntimeError("worker closed response pipe")
        return line.split()

    def _copy(self, job):
        """Copy right away, before another request can take the source."""
        source, move = job.copy
        print("copy", source, job.slot, job.base, job.extent, int(move), file=self.writer, flush=True)
        if self._read() != ["copied", str(job.slot)]:
            raise RuntimeError("copy mismatch")

    def _turn(self, job, chunk):
        slot = job.slot
        ids, limit, temp, top_p, seed = job.params
        if job.cancel.is_set():
            if job.sent:
                print("cancel", slot, file=self.writer, flush=True)
                answer = self._read()
                if answer[:-1] != ["cancelled", str(slot)]:
                    raise RuntimeError("cancellation mismatch")
                kept = int(answer[-1])
                job.left = replace(idle_hint(job), extent=kept, ids=ids[:kept]) if kept else None
            return True, None
        if not job.sent:
            job.sent = True
            meta = [len(job.images)] if job.images else []
            for pos, img in job.images:
                meta.extend((pos, img.h, img.w, img.digest))
            print("begin", slot, job.base, job.extent, int(job.reuse), chunk, len(ids), limit, temp, top_p,
                  seed, *ids, *meta, file=self.writer, flush=True)
        else:
            print("advance", slot, chunk, file=self.writer, flush=True)
        fields = self._read()
        while fields[0] == "patch":
            index = int(fields[1])
            if not 0 <= index < len(job.images) or job.count:
                raise RuntimeError("unexpected image patch")
            self.writer.buffer.write(job.images[index][1].data)
            self.writer.buffer.flush()
            fields = self._read()
        return self._reply(job, fields)

    def _reply(self, job, fields):
        slot = job.slot
        ids, limit = job.params[:2]
        if len(fields) < 3 or fields[1] != str(slot):
            raise RuntimeError("response slot mismatch")
        if fields[0] == "prefill":
            left = len(ids)-int(fields[2])
            if job.count or not 0 < left < job.remaining:
                raise RuntimeError("invalid prefill boundary")
            job.remaining = left
            return False, None
        if fields[0] != "tokens":
            raise RuntimeError("unexpected response type")
        tokens = list(map(int, fields[2:]))
        job.count += len(tokens)
        if self.profiling:
            job.times.append((time.monotonic(), job.count))
        if (len(tokens)>6 or job.count>limit or 1 in tokens[:-1] or
                any(t<0 or t>=129280 for t in tokens)):
            raise RuntimeError("invalid output group")
        if tokens[-1] != 1 and job.count < limit:
            return False, (tokens, None)
        data = self._read()
        if len(data) != 4 or data[0] != "time":
            raise RuntimeError("missing timing record")
        timing = dict(prompt_seconds=float(data[1]), decode_seconds=float(data[2]),
                      cache_n=int(data[3]), queue_seconds=job.admitted-job.created)
        if self.profiling:
            timing["local_token_groups"] = job.times
        result = job.count, "stop" if tokens[-1]==1 else "length", timing
        return True, (tokens, result)
