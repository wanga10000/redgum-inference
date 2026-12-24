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

**Let the machine sleep with the model loaded.** At suspend the driver moves all VRAM to host memory, and 61 GiB do not fit beside the expert pools. This item empties the cards first and fills them again afterwards:

- The 46 GiB of experts are dropped and read from the checkpoint again.
- Everything else, 14.4 GiB of fixed weights, histories and scratch, is written to an unnamed file in `build/cache` and read back. The file takes its space while the worker runs.

About 0.7 GiB stay on the cards, all of it the driver's and the runtime's own. The host pools do not change. Card memory is mapped through HIP's virtual memory calls, so everything returns to the same address and no pointer, history or placement needs an update.

The worker's port 18081 (loopback) gets three `POST` paths without a body:

- `/power/park`: empty the cards. HTTP 409 if a request is active. The next request fills them again.
- `/power/hold`: the same, but new requests wait until `/power/unpark`, or for 90 s awake. Use it right before suspend.
- `/power/unpark`: fill the cards and answer when the worker is ready.

`/health` adds `power`, `active` and `idle_seconds`. The cards report the freed memory about a second after the answer.

The item also puts the host pools on 2 MiB pages and registers them in ranges of 256 experts. Otherwise the driver moves 330,000 page tables one by one, which takes 20 s or more. For the same reason hide any other AMD GPU from the worker, for example with systemd's `DevicePolicy=closed` and `DeviceAllow` for `/dev/kfd` and both render nodes.

Measured with suspend-to-idle (`freeze`), 210 W:

| | 256K pool | 512K pool | Serial mode |
|---|---|---|---|
| Written to disk before sleep | 12.8 GiB, 4.5 s | 14.4 GiB, 5.2 to 7.4 s | 12.5 GiB, 4.3 to 4.8 s |
| From the wake-up until the worker is ready | 10.7 s (1 run) | 10.5 to 12.3 s (14 runs) | 11.1 and 11.3 s (2 runs) |

- A wake packet over Wi-Fi to the end of a short reply in an 8K chat takes 12.8 to 13.3 s with the 512K pool (4 runs).
- The CPU package draws 51 W asleep and 77 to 81 W awake and idle (3 runs). The GPUs do not report power while asleep.
- The host has 15 GiB available right before sleep.
- Replies were identical before and after in every run that compared them. With both pools full (four or two chats of 120K tokens) every chat kept its whole prefix, and requests sent to all of them at the moment of the wake-up gave the same replies.
- The file adds up to 14.4 GiB of SSD writes per sleep.
- Decode speed did not change. Reading an 8K prompt went from about 1,257 to 1,337 tok/s (2 runs each), and startup from 135 s or more to 105 s. Both were measured before the cards were emptied completely.
- Ubuntu's 7.0.0-48 kernel crashed in `amdgpu` when it suspended with a model loaded on both cards. 7.0.0-56 works.
- Without help, the cards sometimes do not come back. On resume `amdgpu` reads a firmware counter twice, 100 ms apart, and skips the GPU reset if it did not change, but the counter only moves every 108 ms. The SMU then stops answering until a reboot. The check missed in 3 of 40 suspends on two R9700. A kretprobe that makes `soc24_need_reset_on_resume()` return true fixed them.
- Not tested: S3.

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
