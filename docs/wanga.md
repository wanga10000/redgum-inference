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
