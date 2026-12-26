# Optional changes

Reference code for discussion, based on v0.4.0. Every item is one commit with its own switch. Names, structure and defaults are only suggestions.

**Status:** built and tested on v0.4.0 with a Threadripper PRO 3995WX and two R9700s at 210 W. Each problem below was first reproduced with only `FUNC_9` on, which runs the original code paths. Unless a run count is given, each case ran once.

## Usage

Everything is off by default. Edit `wanga.conf` in the repository root:

```ini
WANGA_FUNC_4=1
WANGA_FUNC_6=1
```

Or set a switch for one launch. The environment wins over the file:

```bash
WANGA_FUNC_4=1 scripts/serve.sh worker
```

`WANGA_CONFIG=/path/to/file` selects another file. Restart the worker and the adapter after a change. The worker prints the active items at startup as `wanga func=... speed=...`.

## Overview

The numbers are the same as in the [v0.3.0 branch](https://github.com/wanga10000/redgum-inference/tree/wanga-patches-0.3.0). FUNC_2, FUNC_3 and SPEED_1 to SPEED_7 are left out because v0.4.0 has its own version or gains little from them. FUNC_1 and FUNC_5 are left out because they only matter on hosts with little free RAM or during conversion.

**Carried over from v0.3.0, not in v0.4.0**

| Item | What it does |
|---|---|
| [`FUNC_4`](#wanga_func_4) | Reduces `max_tokens` to the remaining context |
| [`FUNC_6`](#wanga_func_6) | Reuses the prefix before a new image |
| [`FUNC_7`](#wanga_func_7) | Keeps idle prefixes and lends only the unused context |

**New since v0.4.0**

| Item | What it does |
|---|---|
| [`FUNC_8`](#wanga_func_8) | Removes a refusal direction at run time |
| [`FUNC_9`](#wanga_func_9) | CPU map for a Threadripper PRO 3995WX |
| [`FUNC_10`](#wanga_func_10) | Continues thinking chats without a full read in every slot |
| [`FUNC_11`](#wanga_func_11) | Uploads the vision weights faster |
| [`FUNC_12`](#wanga_func_12) | Serves the local network with an API key |
| [`FUNC_13`](#wanga_func_13) | Lets the machine sleep with the model loaded |
| [`FUNC_15`](#wanga_func_15) | Resumes at any point of a chat, also when its middle changed |
| [`FUNC_16`](#wanga_func_16) | Keeps a chat that the client has stopped |
| [`SPEED_8`](#wanga_speed_8) | Decodes faster in long contexts |
| [`SPEED_9`](#wanga_speed_9) | Reads less when several clients chat at once |
| [`SPEED_10`](#wanga_speed_10) | Selects faster in layer 20 of long contexts |
| [`SPEED_11`](#wanga_speed_11) | Lends the second half of a 512K pool too |

## Speed comparison

### Short prompts and whole requests

![With short prompts the decode speed of v0.4.0 is the same with and without the items. Requests that return to a chat, add an image or continue a thinking chat take 0.3 to 2.5 seconds with them instead of 8.5 to 28.](wanga-v0.4.0.svg)

All four ran on this machine with the same prompts. The two v0.4.0 bars come from one binary on the same day, the two v0.3.0 bars from the day before.

| Bar | Build | On |
|---|---|---|
| 0.3.0 | v0.3.0 | CPU map for this machine only |
| wanga-0.3.0 | [`wanga-patches-0.3.0`](https://github.com/wanga10000/redgum-inference/tree/wanga-patches-0.3.0) | the same CPU map and all 14 items |
| 0.4.0 | v0.4.0 | `FUNC_9` only, the same CPU map |
| wanga-0.4.0 | this branch | `FUNC_4`, `6`, `7`, `9`, `10`, `11`, `13` and `SPEED_8` to `SPEED_11` |

- **Decode, 1 to 4 clients:** `tests/bench_concurrent.py` from this repository with `--check-reference`. Median of 3 runs, 512 greedy tokens per client. All replies matched the bundled v0.2.0 references. `SPEED_8` and `SPEED_10` are not active here because the prompts are far below 32,768 tokens.
- **Decode, idle 34K chat:** 512 greedy tokens for a different short prompt while another chat stays cached. Median of 4.
- **Whole request:** from sending the request to the end of a short answer, median of 3. The thinking chat is the median of its second and third turn.
- **Back to 36K chat:** after a 7.5K chat. **Back to 37K chat:** after two side chats with the same system prompt.
- **Images:** the images were already encoded in most runs, so the gain of `FUNC_11` is not in these bars.
- **n/a:** the v0.3.0 adapter always turns thinking off.

### Long contexts

![SPEED_8 to SPEED_11 do not change the decode speed at 24K. For one client they add 1 percent at 48K, 6 percent at 100K, 11 percent at 180K and 14 percent at 240K. They add 9 percent for two clients and 5 percent for four. Most of it comes from SPEED_8.](wanga-v0.4.0-long.svg)

This branch with the same `FUNC` items as above. Only `SPEED_8` to `SPEED_11` differ between the bars.

- **Measured:** decode speed only. The whole prompt is already in the prefix cache, which was checked for every request. The rate is the one `tests/bench_concurrent.py` calls `group_decode`: all tokens after the first of each client, divided by the time from the first token to the end of the last reply. That script turns the cache off and would read each prompt again, so a small client with the same formula was used.
- **Requests:** 512 tokens per client, thinking on, temperature 1, top-p 0.95. Median of 3 seeds. All bars use the same prompts and seeds, and all 33 replies were identical across the bars.
- **Prompts:** generated data followed by a question about it. One client reads an event log and writes TypeScript. The other clients get a scheduling problem, a Chinese story and an English report.
- **Setup:** one server start per bar, 256K context pool, 210 W per card.
- **24K** is below the start of `SPEED_8` and shows the noise between the starts. The same noise is in the other bars, so small differences between the second and the third bar mean little.
- **`SPEED_9`** changes how much of a prompt is read again, which this chart does not show. See [its section](#wanga_speed_9).

# Carried over from v0.3.0

## WANGA_FUNC_4

**Clamp `max_tokens` to the remaining context.** Clients that always send a large limit get HTTP 400 once the prompt grows. The limit is reduced to what is left, counting image tokens. A prompt that does not fit on its own is still refused.

- With `max_tokens` 262144, v0.4.0 answers HTTP 400 even for a short prompt. With this item the request runs.

## WANGA_FUNC_6

**Reuse the prefix before a new image.** The prefix cache compares one identity string for all images and only accepts checkpoints after the last image. Adding an image to a chat therefore reads the whole conversation again. This item compares the images one by one and resumes at the last checkpoint before the first difference. It never resumes inside an image.

- Adding a second image to an 11K chat: 11,294 tokens read before, 598 after (9.3 s to 2.5 s, median of 3).
- Four users sending images at once: 33 of 33 answers were correct.
- Wording can differ slightly from a full read. The same happens when a text chat resumes from its prefix without this item.
- The scheduler compares tokens and cannot tell images apart. Chats that differ only in their images can be placed on each other's slot. They then read again from the first image.

## WANGA_FUNC_7

**Keep idle prefixes, and lend only the unused context.** All clients share one context pool. This item only applies with `REDGUM_CONCURRENT=1`.

Two problems it addresses:

1. **Idle chats lose their prefix too easily.** An idle chat is recorded with its full reservation (prompt plus `max_tokens`), and a request that finds no room is placed at position 0, on top of whatever is there. A new chat that shares a system prompt with an idle chat also takes its place.
2. **One kept prefix stops all lending.** The pool beyond 32K is lent to hot experts, but only while no prefix or active request reaches it. Keeping more prefixes would therefore make decoding slower.

What changes:

1. **Placement** (`server/scheduler.py`): record the length in use, and take the place that costs the fewest tokens: those of the new prompt that have to be read plus those that idle chats would lose. Age matters only when every place would destroy something. A chat then counts half after five minutes, so small and old ones go first.
2. **Lending** (`src/assist_store.hpp`, `src/sequences.hpp`, `src/worker.cpp`): each lent slot knows which positions it covers. Slots that overlap a kept prefix or an active request are skipped, and the rest are still lent. Long chats can borrow too. The loan that v0.4.0 gives to a new short prompt follows the same rule.

Active requests are never moved, and a request still waits when only active ones are in the way. The worker still checks every range and token itself. There is no gain when the chats do not fit in the pool together.

| Return to an idle chat after | Tokens read, off | Tokens read, on |
|---|---|---|
| A 7.5K chat, when the 36K idle chat had reserved almost the whole pool | 36,029 | 10 |
| Two side chats with the same system prompt (37K idle chat) | 29,792 | 13 |
| One short request with `cache_prompt` off (34K idle chat) | 34,277 | 10 |

- With a 34K idle chat, a short greedy request ran at 73.2 tok/s without this item and 74.9 with it (median of 4). Without an idle chat both gave about 75.
- One cost: the first side chat gets its own place, so it reads the shared system prompt once more. With a 25K main chat, which v0.4.0 keeps by itself, that cost 3.4 s.

`tests/test_placement.py` checks the placement rules without a worker.

# New since v0.4.0

## WANGA_FUNC_8

**Remove a refusal direction at run time.** This gives the effect of a rank-1 abliteration LoRA without changing the checkpoint. Every output `y` that the main model writes to the residual streams becomes `y - s * (r · y) * r`, where `r` is one unit vector shared by all layers and `s` is the strength.

```ini
WANGA_FUNC_8=1
REDGUM_REFUSAL=/path/to/direction.f32
REDGUM_REFUSAL_SCALE=1.0
```

- The file holds 5,120 little-endian float32 values. The worker normalizes them. **No vector is included in this branch.**
- The vector I use comes from the [AtomicChat uncensored LoRA for V4.1 Flash 1214](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GGUF). The worker does not load the LoRA file itself.
- It covers attention, the shared and routed experts, and the Engram value, for prompts, single tokens and verified drafts. Embeddings are not changed.
- The DSpark draft model is not changed either. The main model still chooses every token, so this can only affect how many drafts are accepted.
- The v0.4.0 estimate of the next layer's experts ignores the direction. It only decides what to read early.
- With the switch off, or with a strength of 0, the original kernels run.
- The direction reduces refusals. It does not change what the model states as fact on topics where its training is one-sided.

## WANGA_FUNC_9

**CPU map for a Threadripper PRO 3995WX.** The thread layout expects an EPYC 7642 with four NUMA nodes and three cores per L3. This item maps it onto 64 cores with four per L3 and one NUMA node (NPS1).

- Threads that share an L3 on the reference machine still share one. Each group uses three of the four cores, so one core per L3 stays free.
- With one NUMA node there is nothing to bind, so the expert pools skip the per-node memory policy.
- `tools/preflight.py` checks for this layout instead of the reference one. The worker does not fit this CPU without this item.
- Leave it off on every other CPU.

## WANGA_FUNC_10

**Keep a checkpoint before the end of the prompt in every slot.** The first of the four chat slots has ten checkpoints. The other three have four, and only for the shared system prompt and the ends of a request. A thinking prompt ends with `<think>`, which the template removes in the next turn. No checkpoint of the last turn is usable then, so those slots read the chat again from the start or from the end of the system prompt.

- This item adds the checkpoint that the first slot already has, at the last multiple of 128 before the end, and a fifth place to hold it.
- It uses 30 MiB more per card.
- Without thinking nothing changes, because the end of the prompt still matches.

| Next turn of a thinking chat in the second slot | Off | On |
|---|---|---|
| 13.9K tokens, short system prompt | 13,865 tokens, 11.4 s | 41 tokens, 1.3 s |
| 18.2K tokens, 4.6K system prompt | 13,582 tokens, 11.1 s | 42 tokens, 1.2 s |

## WANGA_FUNC_11

**Keep the vision weights in private memory.** The worker maps `vision.safetensors` and uploads it for every new image. The driver cannot pin a file mapping, so each block fails to pin and is copied another way. The kernel log then gets 942 lines of `init_user_pages: Failed to get user pages` per image. This item reads the file into private memory once at startup.

- Encoding a new 1280x720 image: 0.61 to 0.64 s before, 0.25 s after (3 images each). The kernel messages are gone.
- The 0.9 GiB can no longer be dropped by the kernel when memory gets tight.

## WANGA_FUNC_12

**Serve the local network with an API key.** The adapter only listens on loopback and has no authentication, so another computer needs a tunnel. With this item it also accepts clients from one network, and they must send a key.

```ini
WANGA_FUNC_12=1
REDGUM_LAN_NET=192.168.1.0/24
REDGUM_API_KEY_FILE=/path/to/key
```

- The key is sent as `Authorization: Bearer` or `x-api-key`. A missing or wrong key gets HTTP 401. Connections from any other network are dropped.
- Clients on the same machine work as before, without a key. Requests with an `Origin` header are still refused.
- The key file is read for every request, so a new key needs no restart. The adapter does not start without a network and a key.
- Traffic is plain HTTP. Use it only on a network you trust. The worker's port 18081 stays on loopback.
- It only changes the adapter, so the worker does not list it at startup.

## WANGA_FUNC_13

**Let the machine sleep with the model loaded.** At suspend the driver moves all VRAM to host memory, which the expert pools already fill. This item empties the cards first and fills them again afterwards:

- The experts on the cards (46 GiB) are dropped and read from the checkpoint again.
- Everything else, up to 14.4 GiB of fixed weights, histories and scratch, is written to an unnamed file in `build/cache` and read back. The file takes its space while the worker runs.

About 0.7 GiB stay on the cards, all of it the driver's and the runtime's own. The host pools do not change. Card memory is mapped through HIP's virtual memory calls, so everything returns to the same address and no pointer, history or placement needs an update. Every chat keeps its prefix.

The worker's port 18081 (loopback) gets three `POST` paths without a body:

- `/power/park`: empty the cards. HTTP 409 if a request is active. The next request fills them again.
- `/power/hold`: the same, but new requests wait until `/power/unpark`, or for 90 s awake. Use it right before suspend.
- `/power/unpark`: fill the cards and answer when the worker is ready.

`/health` adds `power`, `active` and `idle_seconds`. The cards report the freed memory about a second after the answer.

The item also puts the host pools on 2 MiB pages and registers them in ranges of 256 experts, so the driver has no page tables of theirs to move at suspend and resume.

It works in concurrent and serial mode. Suspending and waking the machine is left to the host.

## WANGA_FUNC_15

**Resume at any point of a chat.** Clients change the middle of a conversation: old images or tool results become a short text, a history is compacted, or several agents start from one system prompt. The prefix cache can only resume at a checkpoint, so v0.4.0 then reads large parts again, often from the start.

Only the 128-token windows need a checkpoint. The compressed rows of layers 2, 8, 14 and 20 stay on the cards for the whole chat and are right up to the first difference. This item goes back 128 tokens from the first difference and reads them again, which fills the windows. During that pass each position only sees window keys from the new start on, and the compressed rows are read but not written. This is the bounded replay that DeepSeek describes for this model, and vLLM uses it by default.

1. **Replay** (`src/prefix_cache.hpp`, `src/batch.inc`, `src/matrix_attention.inc`): used when it saves at least 1,024 tokens over the best checkpoint. Otherwise the checkpoint is used as before. The replay leaves a checkpoint at the first difference, so another change after it needs no second replay.
2. **Copy** (`src/sequences.hpp`, `server/scheduler.py`): when the chat with the longest common start cannot be continued in place, its rows are copied to the new place on the card. The old chat stays available, unless the request still contains its end. Then the request is the same chat and replaces it. The scheduler copies as soon as it has chosen the place, so no other request can change the old chat in between. This part needs `FUNC_7`.

- It uses no extra memory. The decode kernels are unchanged.
- The replayed windows are close to those of a full read, but not equal. Wording can differ, as it already does between a checkpoint and a full read.

| Next request (one run each) | Tokens read, off | Tokens read, on | First token |
|---|---|---|---|
| One old file in the middle of a 25K chat became a short text | 23,398 | 14,600 | 17.4 to 10.3 s |
| Four old images of a 68K chat became text | 67,681 | 53,307 | 53.8 to 43.4 s |
| Another question right after an image was replaced (10.6K) | 10,631 | 139 | 8.5 to 1.8 s |
| Second agent with the same 13.7K system prompt | 15,924 | 2,364 | 11.4 to 4.5 s |
| Back to an early part (23K) of a 61K chat | 23,083 | 147 | 18.2 to 1.8 s |

- Answers: 93 of 93 checked questions about edited chats were right with and without it. With a replay forced on almost every request, 200 of 200 word problems and 118 of 120 table lookups just before the resume point were right, the same as without it, with the same two misses.
- Random test: 64 runs of five minutes with one to four clients that start, continue, branch, edit and cancel chats, partly with images. 2,801 requests with 521 replays and 325 copies, 32 of them moves. The worker did not stop and no checked answer was wrong.
- Speed when nothing changed in the middle: two rounds with 2K to 100K prompts, both sides from the same state. All 62 texts were identical. Full reads of 8K and 100K and two or four clients at once differed by at most 0.4%. Full reads of 24K took 0.4% less time with it (20 per side). Decoding differed by 0.0% to -0.3% at 8K to 100K and by -0.8% at 2K.
- With four other chats in the pool one of them still has to go, as before.

## WANGA_FUNC_16

**Keep a chat that the client has stopped.** In concurrent mode the worker clears the prefix cache of a request that is cancelled, while the prompt is read or during the answer. The next message then reads the whole chat again. Serial mode already keeps it.

1. **While reading or answering** (`src/sequences.hpp`, `src/prefix_cache.hpp`): the worker saves a checkpoint where it stopped, like at the end of a normal answer. Its `cancelled` reply also says how many rows it kept, and the scheduler remembers them.
2. **Before the first slice** (`server/scheduler.py`): the worker has not touched the chat yet, so the scheduler only remembers it again. This part needs `FUNC_7`.

It works without `FUNC_15`. With both on, a request that changes something before the stopping point also resumes. A stopped chat takes room in the pool like any other idle chat. Requests with `cache_prompt: false` are still cleared.

| Client stops, then sends (one run each) | Tokens read, off | Tokens read, on | First token |
|---|---|---|---|
| While a 29K prompt is read, the same prompt | 29,250 | 0 | 20.8 to 0.1 s |
| While 20K new tokens of a 37K chat are read, another question | 36,564 | 84 | 27.9 to 1.3 s |
| During the answer, the next question (21K) | 21,326 | 99 | 16.4 to 0.9 s |
| While it thinks, the next question (21K) | 21,026 | 34 | 16.3 to 0.4 s |
| While it waits behind another client, the same prompt (20K) | 19,640 | 3,256 | 16.2 to 5.0 s |

- Stop test with only this item on and `FUNC_15` off: the 12 requests after a stop read 5,908 instead of 149,676 tokens and waited 16.5 instead of 120.1 s for their first token in total. The checked answers were the same as without it.
- Random test with `FUNC_15` on: six runs of five minutes with one to four clients that often stop their requests. 300 requests with 64 replays and 43 copies, 9 of them moves. The worker did not stop and no checked answer was wrong.
- Speed without a stop: one round with 2K to 100K prompts and one, two and four clients, with `FUNC_15` and this item on or both off. All 31 texts were identical. Full reads of 8K to 100K differed by -1.4% to 0.7% in time, decoding by -0.2% to -0.4%.

## WANGA_SPEED_8

**Decode faster in long contexts.** Layers 24, 28, 32 and 36 score only the 2,048 blocks of keys that layer 20 has chosen. The original code scores every key and then masks the others.

- One client gains 3% at 48K, 6% at 100K and 10% at 180K and 240K. See [Long contexts](#long-contexts) for all cases and the method. The text was identical in every run.
- It starts at 32,768 tokens. Shorter chats gain too little from it and keep the original path.
- It needs no extra memory. It stores the block numbers where the original code stores the mask, and the scores where it stores the block maxima.
- Prompt reading is unchanged.

## WANGA_SPEED_9

**Read less when several clients chat at once.** `FUNC_7` places new chats directly behind each other. When a chat comes back with a longer prompt while its neighbour is running, it does not fit in its old place and is read again from the start in another one. This item only changes the placement and needs `FUNC_7`.

- A new chat starts 1/32 of the pool behind a running one, 16K tokens with the 512K pool. There is no gap once the chats use more than their even share of the pool.
- Going back to an early part of a long chat no longer reserves the whole old length. That part is read again.

Four clients with 5 turns each, 512K pool. Every turn adds up to 4,500 characters of source code and a question, answers are 128 greedy tokens, and `max_tokens` counts as 65,536 for the placement:

| | Off (9 runs) | On (3 runs) |
|---|---|---|
| Follow-ups read again from the start | 61 of 144 | 2 of 48 |
| Prompt tokens read by the follow-ups, per run | 53,552 | 15,403 |
| Time to the first token of a follow-up, mean of the medians | 26.8 s | 17.7 s |
| Whole run | 153 s (105 to 193) | 114 s (105 to 120) |

- `SPEED_11` was on in 9 of the 12 runs. The runs use 3 sets of prompts. Clients arrive at slightly different times, so single runs differ a lot.
- One cost: with the pool almost full, a request can have to wait where it would have fitted without the gaps. In a simulation of 6,000 random groups of four new chats this happened to 15 groups with the 512K pool and 231 with 256K.

## WANGA_SPEED_10

**Select faster in layer 20 of long contexts.** Layer 20 chooses 2,048 blocks and then the best 512 positions out of all positions. Those 512 are always inside the chosen blocks, so this item looks only there. It needs `SPEED_8` and starts at the same length.

| One client, 512 tokens, mean of 5 seeds | Change in decode speed |
|---|---|
| 100K | +0.7% (-1.0 to +2.6) |
| 180K | +3.0% (+0.9 to +5.3) |
| 240K | +1.6% (-1.1 to +3.5) |

- The method is the one described in [Long contexts](#long-contexts), with the 512K pool and `SPEED_8` on in both cases. The text was identical in all 15 pairs.

## WANGA_SPEED_11

**Lend the second half of a 512K pool too.** `FUNC_7` lends unused context space to hot experts, but only from the first 256K positions. This item covers the whole pool. It needs `FUNC_7` and does nothing with a 256K pool. With `SPEED_9` the chats spread further into the second half, so more of the first half can be in use.

- Free slots per card with two 24K chats that reserve 64K each: 34 before, 125 after. Four 8K chats: 18 to 31 before, 60 to 63 after.
- The gain is small. Two and four clients with 8K to 100K prompts decoded 0.5% faster on average (4 cases, 3 seeds each, 0.0 to +1.6%). The text was identical in all 12 pairs.
