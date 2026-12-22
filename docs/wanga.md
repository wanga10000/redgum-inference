# Optional changes

Reference code for discussion, based on v0.3.0. Every item is one commit with its own switch. Names, structure and defaults are only suggestions.

- Test machine: Threadripper PRO 3995WX (64 cores, NPS1), 256 GB DDR4-3200 in eight channels, two R9700 32 GB at a 210 W limit, native 1214 weights. This host also needs its own CPU map, which is not part of this branch.
- Run counts are given because most are small. The timings for SPEED_2 and SPEED_3 were taken before the switches were added, with the same code enabled by other environment variables.

## Usage

Everything is off by default. Edit `wanga.conf` in the repository root:

```ini
WANGA_SPEED_1=1
WANGA_FUNC_2=0
```

Or set a switch for one launch. The environment wins over the file:

```bash
WANGA_SPEED_1=1 scripts/serve.sh worker
```

`WANGA_CONFIG=/path/to/file` selects another file. Restart the worker and the adapter after a change. The worker prints the active items at startup as `wanga speed=... func=...`.

## WANGA_FUNC_1

**Configurable memory margin for expert registration.** Registration stops when `MemAvailable` drops below 16 GiB. The worker then fails later with "staging requires registered pools". `REDGUM_REG_MARGIN_GIB` changes the limit.

- On this host the real cause was a 4 GiB crash kernel reservation. Removing it was the better fix, and the default margin then worked.

## WANGA_FUNC_2

**Thinking per request.** The adapter accepts `chat_template_kwargs.enable_thinking` and `reasoning_effort`. Text before `</think>` is returned as `reasoning_content`, in both streaming and normal replies. Requests that ask for nothing keep thinking off.

- Three of three thinking requests with a tool returned a correct call.

## WANGA_FUNC_3

**Model card sampling by default.** A request without `temperature` uses temperature 1.0 and top-p 0.95 instead of greedy decoding. Some clients never send a temperature, and long greedy replies without thinking could fall into repetition.

## WANGA_FUNC_4

**Clamp `max_tokens` to the remaining context.** Clients that always send a large limit got HTTP 400 once the prompt grew. The limit is now reduced to what is left, counting image tokens.

## WANGA_FUNC_5

**Configurable legacy RAD size for conversion.** A checkpoint built by another `rad-convert` run can differ by a few hundred bytes in its string section. `REDGUM_MAIN_RAD_SIZE` and `REDGUM_DRAFT_RAD_SIZE` replace the two fixed sizes. All tensor checks stay in place.

## WANGA_FUNC_6

**Reuse the prefix before a new image.** The prefix cache compares one identity string for all images and only accepts checkpoints after the last image. Adding an image to a chat therefore reads the whole conversation again. This item compares the images one by one and resumes at the last checkpoint before the first difference. It never resumes inside an image. Encoded images were already cached by v0.3.0, so old images are not encoded again.

| One run each | Positions read, off | On | Seconds, off | On |
|---|---|---|---|---|
| Second image, 3.7K-token chat | 3,681 | 620 | 6.50 | 2.95 |
| Second image, 42K-token chat | 42,094 | 620 | 31.71 | 3.24 |
| First of two images replaced | 3,681 | 1,238 | 6.54 | 3.87 |
| Images removed, text chat continues | 2,452 | 9 | 4.76 | 0.18 |

- Replies named the codes in the new images correctly after either image was replaced.
- Wording can differ slightly from a full read. The same happens in text chats without this item: resumed and full reads differed in five of five prompts.
- Four clients sent images at the same time: chats with identical text and different images, chats with different text, and three image chats next to a long text reply. All 33 answers named only the codes of their own images, with this item off and on.
- The scheduler compares tokens and cannot tell images apart. Chats that differ only in their images can be placed on each other's slot. They then read again from the first image, but the answers stay correct.

## WANGA_FUNC_7

**Keep idle prefixes, and lend only the unused context.** All clients share one context pool. This item only applies with `REDGUM_CONCURRENT=1`.

Two problems in v0.3.0:

1. **Idle chats lose their prefix too easily.** An idle chat was recorded with its full reservation (prompt plus `max_tokens`), and a request that found no room was placed at position 0, on top of whatever was there. A new chat that shared a system prompt with an idle chat also took its place.
2. **One kept prefix stops all lending.** The pool beyond 32K is lent to hot experts, but only while no prefix or active request reaches it. Keeping more prefixes would therefore make decoding slower.

What changes:

1. **Placement** (`server/scheduler.py`): record the length in use, and take the place that costs the fewest tokens: those of the new prompt that have to be read plus those that idle chats would lose. Age matters only when every place would destroy something. A chat then counts half after five minutes, so small and old ones go first.
2. **Lending** (`src/assist_store.hpp`, `src/sequences.hpp`, `src/worker.cpp`): each lent slot knows which positions it covers. Slots that overlap a kept prefix or an active request are skipped, and the rest are still lent. Long chats can borrow too.

Active requests are never moved, and a request still waits when only active ones are in the way. The worker still checks every range and token itself.

Tokens read again, one run each, greedy, with a code hidden in every prompt. Prompt lengths differ by up to 1.5% between the two columns:

| Case | Off | On |
|---|---|---|
| Return to a 49K chat after a 9K chat | 49,196 (36.5 s) | 10 (0.39 s) |
| Return to a 34K chat after two agents with the same system prompt | 26,354 (20.4 s) | 12 (0.55 s) |
| Return to a 43K chat after six minutes and another chat | not run | 12 (0.38 s) |

- **No gain when nothing fits:** with five small chats beside a 34K chat, then back to the last four, three of four were read again without this item and three or four with it. With four clients filling the pool and one disconnecting, one of the other three was read again without this item, and none or one in two runs with it.
- 25 of 26 answers were right on both sides, and the same one was wrong. Replies with one, two and four clients did not change.

Decode speed of short greedy requests while a 49K chat is idle, tokens/s, alternating order in one process:

| Clients | Lending all or nothing | Lending the unused part | Gain |
|---|---|---|---|
| 1 | 61.74, 61.72, 61.83, 61.45 | 63.37, 63.21, 63.34, 63.12 | +2.6% |
| 2 | 71.71, 72.24, 72.41 | 73.89, 74.53, 74.10 | +2.8% |

This is the speed without an idle chat (62.96 to 63.57 and 73.18 to 74.30). An earlier comparison, two runs each in a fixed order, showed no gain for one client and 1.5% for two.

The 512K pool (`REDGUM_DOUBLE_HISTORY=1`) was run once: two chats with 224K reservations each, one across the 256K boundary, continued together and again after other requests with 10 or fewer tokens read. All answers were right.

## WANGA_SPEED_1

**Restore the borrowed draft arena from pinned pages.** After a prompt, the draft weights return to the GPU from pageable memory, one synchronous block at a time. This pins each retained block when it is first filled and queues all uploads.

| Restore time per prompt | Off | On |
|---|---|---|
| 7.4K to 8.5K-token prompts, median of 6 off and 11 on | 0.40 s | 0.06 s |

- The first restore after a start still reads from the SSD (1.16 s).
- At most 44 blocks per card are pinned, about 3 GiB. They are the blocks that `DS_DRAFT_RAM` already keeps. They are unpinned when memory gets tight.
- Greedy and sampled replies matched the earlier reference runs.
- The gain is a fixed time per prompt, so it matters most for short ones.

## WANGA_SPEED_2

**Speculative sampling for one active request.** Drafts are used at temperature 0 only. With this item a draft token is kept with its probability under the target distribution. After a rejection the next token is drawn from that distribution without the rejected token, so the output follows the same distribution as plain sampling.

| Eight prompts, temperature 0.7, top-p 0.95, one pass | Off | On |
|---|---|---|
| Tokens/s | 38.51 | 62.43 |

- A synthetic test of 12 cases with 300,000 draws each found no deviation (largest z 2.54).
- The random numbers are consumed differently, so a fixed seed gives different text than plain sampling.

## WANGA_SPEED_3

**Drafts for two active requests.** Two clients normally verify one token each per step. This gives each client up to two draft rows, admitted by the gap between the two best draft scores (1.5 and 2.5 greedy, 2.2 and 3.8 sampled). From four rows on, the step is split into two staggered passes, so the CPU computes experts for one client while the GPUs run attention for the other.

| Two clients, 512 tokens each, joint tokens/s | Off | On |
|---|---|---|
| Greedy, TypeScript and fiction | 60.80, 61.10 | 67.85, 67.54, 67.36 |
| Greedy, SQL and explanation | 64.48 | 72.45, 72.38 |
| Sampled, TypeScript and fiction | 57.38, 57.17 | 64.17, 63.96 |

- Greedy replies matched the bundled v0.2.0 references. Sampled replies matched with the same seeds and arrival order.
- Sampled requests need `WANGA_SPEED_2` as well. One client changed by −0.4% and four by +0.6%.
- Long contexts, the 512K pool and long runs were not tested.

## WANGA_SPEED_4

**Queue GPU work before waiting for the CPU team.** In the staggered verifier the second pass waited for the CPU experts of the first pass before it queued its own GPU work. Now the GPU work is queued first, and the wait happens just before the next CPU rows are published.

| Four clients, greedy, 512 tokens each, joint tokens/s | Off | On |
|---|---|---|
| Mean of 2 | 77.16 | 82.76 |

- Replies matched. The item only acts when the verifier runs in two staggered passes.

## WANGA_SPEED_5

**Draft for two clients in one batch.** SPEED_3 drafts for each client in turn. This runs both drafts as one batch of ten rows and splits the four extra verifier rows by the estimated chance that each draft token is accepted, up to three per client. It needs `WANGA_SPEED_3`.

| Two clients, 512 tokens each, joint tokens/s | Off | On |
|---|---|---|
| Greedy, TypeScript and fiction | 70.20, 71.06 | 74.63, 74.41 |
| Greedy, SQL and explanation | 75.04 | 79.14 |
| Sampled, TypeScript and fiction | 68.53, 68.75 | 72.48, 73.51 |
| Sampled, SQL and explanation | 72.34 | 76.92 |

- Replies matched in all four sets.
- An offline replay of recorded drafts (45 pairs of prompts) compared other ways to split the rows: other cut-offs, expected value, recalibration and online correction. They stayed within −1.7% to +0.7% of this rule on average. Reusing leftover drafts was 1.4% to 3.3% slower.

## WANGA_SPEED_6

**Bound the nucleus with AVX2 before exact sampling.** Sampling computed a double `exp` for all 129,280 tokens. A vectorized bound now finds the few candidates that can be in the top-p nucleus, and only those get the original arithmetic. If the bounds cannot decide, the original full scan runs.

| Sampled, joint tokens/s | Off | On |
|---|---|---|
| One client | 59.7 | 64.5 |
| Two clients | 67.2 | 70.3 |

- Replies matched with the same seeds. It has no effect at temperature 0 or top-p 1.

## WANGA_SPEED_7

**Sample the SSD temperature at most every two seconds.** The prompt path asked for the SSD temperature once per layer. One query can take 9 ms when the SSD is idle.

| Total time, median of 6 | Off | On |
|---|---|---|
| 414 tokens | 2.81 s | 2.44 s |
| 1,323 tokens | 3.80 s | 3.44 s |
| 7,402 tokens | 6.72 s | 6.13 s |

- The throttle limits are unchanged. Replies matched.

## BetterBench

[BetterBench](https://github.com/GGZ14/BetterBench) 26.12.2.2, one worker binary, three runs: all speed items off, only SPEED_2 on, all seven on. The function items 1 to 6 were on in every run, and so was the host's own CPU map.

![Decode and prompt reading speed with all speed items off, only SPEED_2 on, and all seven on](betterbench.svg)

**Which step to read.** All three runs are on this machine, and "all off" is the original v0.3.0 behaviour. BetterBench samples at temperature 0.7 by default, and v0.3.0 only drafts for greedy requests. With one client, the step from "all off" to "all on" is therefore mostly drafts becoming available at all. "Only SPEED_2" removes that effect, so **the step from "only SPEED_2" to "all on" is what the changes add on this machine with drafts already working**. With two or four clients v0.3.0 does not draft in either mode by default, so the first two columns are the same.

Greedy decoding does not have this effect, so there the original code can be compared directly. Same machine, same prompts, 512 tokens per client, combined tokens/s:

| Clients and prompts | v0.3.0 | All seven on | Gain |
|---|---|---|---|
| 1, TypeScript | 62.22, 61.68 | 62.68 | +1% |
| 2, TypeScript and fiction | 60.80, 61.10 | 74.63, 74.41 | +22% |
| 2, SQL and explanation | 64.48 | 79.14 | +23% |
| 4, all of these | 77.04 | 83.12 | +8% |

Each number is one run, and the replies were identical on both sides.

- Temperature 0.7, top-p 0.95, no thinking. Eight requests per cell, one pass per run, 192 of 192 requests succeeded in each run.
- One pass is enough to see the large differences. Treat differences of a few percent as noise.
- SPEED_2 only applies while one request is active, so it changes nothing with two or four clients.

### Decode

Median tokens/s of one client, from its first to its last token: all off / only SPEED_2 / all on. With several clients this includes pauses while the prompts of others are read.

| Workload | 1 client | 2 clients | 4 clients |
|---|---|---|---|
| Code | 35.0 / 69.8 / 74.5 | 27.6 / 28.0 / 45.0 | 17.7 / 17.7 / 19.6 |
| File edit | 34.9 / 73.9 / 82.9 | 27.6 / 27.4 / 42.3 | 14.1 / 15.7 / 17.4 |
| JSON | 35.8 / 72.0 / 79.1 | 29.5 / 29.7 / 42.1 | 14.3 / 14.5 / 15.6 |
| Math | 39.5 / 79.3 / 86.6 | 33.9 / 32.9 / 50.2 | 20.4 / 19.4 / 21.6 |
| Prose | 40.2 / 54.3 / 57.1 | 33.1 / 34.2 / 38.2 | 21.1 / 20.5 / 22.6 |
| Reasoning | 37.0 / 52.0 / 57.8 | 28.8 / 28.6 / 42.5 | 18.1 / 18.4 / 20.1 |
| Summarization | 36.7 / 70.3 / 74.2 | 30.2 / 30.7 / 35.8 | 14.6 / 15.4 / 16.9 |
| Chat | 33.9 / 55.5 / 58.5 | 26.8 / 25.1 / 32.8 | 15.6 / 15.3 / 17.6 |

Geometric mean of the eight workloads:

| Step | 1 client | 2 clients | 4 clients |
|---|---|---|---|
| All off → only SPEED_2 | +78% | -1% | +1% |
| **Only SPEED_2 → all on** | **+8%** | **+38%** | **+11%** |
| All off → all on | +93% | +38% | +12% |

### Prompt reading

One client, median of 4, all off / only SPEED_2 / all on:

| Prompt tokens | Time to first token, s | Tokens/s |
|---|---|---|
| 0.4K | 2.31 / 2.28 / 1.92 | 174 / 176 / 210 |
| 1.5K | 2.88 / 2.89 / 2.53 | 529 / 520 / 591 |
| 5.9K | 5.06 / 5.28 / 4.48 | 1,165 / 1,122 / 1,317 |
| 23.5K | 16.93 / 16.67 / 16.10 | 1,389 / 1,415 / 1,462 |

SPEED_2 does not touch prompt reading, so the difference between the first two columns shows the noise of this test (up to 4%).

In the decode runs, the median time to the first token stayed about the same with one and two clients. With four clients it varied a lot between runs (chat: 1.94 / 1.37 / 1.86 s; file edit: 1.40 / 2.91 / 2.87 s), so one pass cannot show an effect there.
