# Reasoning with compressed / latent tokens: literature review and what it means for PISCO (2026-12-10)

Question: is a decoder that was already trained to read `<MEM>` slots (continuous vectors written by a separate
compressor) an asset for **latent reasoning** (reasoning carried by continuous vectors instead of generated text)?
Terms used throughout: **slot** = one `<MEM>` vector; **CoT** = chain of thought, the text a model writes before its
answer; **latent CoT** = the same steps carried by vectors that are never decoded to words; **text CoT** = the usual
written kind. About 50 papers, 2023 to November 2026. How each was read is in section 7. Numbers are the papers' own,
with model and benchmark; anything marked **(ours)** is our reading or our measurement, not a paper's result.
Not repeated here: the compression papers already covered in [mem_tokens_review.md](mem_tokens_review.md),
[training_review.md](training_review.md) and [literature_scan_2026-11.md](literature_scan_2026-11.md).

## 0. Status (2026-12-10): probe run, topic closed for the moment

The recovery probe of section 4 option 1 (shortlist rank 2) was run with no training: reference finetune
`expQ/ft_mm_4b_184778/model`, 500 rows per set, job 196093, health OK. Script
[scripts/reason/recovery_probe.py](../scripts/reason/recovery_probe.py), results `expQ/reason/recovery_196093/`,
source data `eval_data/reason_src/`. Greedy answer accuracy (higher is better), by how the written reasoning chain
reaches the decoder; rate 8 tokens per slot:

| chain given as | GSM8K test (chain 80 tokens, 11 slots) | Bespoke-Stratos (chain 1,220 tokens, 155 slots) |
|---|---|---|
| full chain, text (ceiling) | .984 | .832 |
| full chain, slots | .760 | .758 |
| no chain (floor) | .168 | .350 |
| last N text tokens, N = number of slots | .506 | .852 |
| chain without its end, text | .654 | .464 (112 rows) |
| chain without its end, slots | .232 | .125 (112 rows) |

Recovery on answer NLL, (none − slots) / (none − text): full chain .712 [.679, .746] GSM8K, .918 [.894, .940]
Stratos; chain without its end .243 [.177, .305] GSM8K, .412 [.326, .506] Stratos.

- **Slots let the decoder copy an answer the chain states; they do not let it continue the derivation.** With the
  last step removed, slots add 6 points over no chain on GSM8K (CI +3 to +10) where text adds 49.
- **On long chains the last 155 text tokens beat 155 slots** (−.094, CI −.126 to −.062): "old steps as slots, last
  steps as text" is the only layout worth testing, as the agent papers of option 4 do.
- **Producing compressed reasoning directly** (the decoder emits slot vectors instead of words; CCoT / CoLaR family,
  with our compressor's slots as regression targets) is not ready: those targets lose the intermediate values, and
  a model trained to emit them inherits the loss. The decoder also has no output that emits a vector.
- Caveats: zero-shot (no math or reasoning text in any training stage); the Stratos "without its end" cut keeps few
  rows; the answer is read in 32 tokens with no written reasoning allowed.
- **Closed for the moment (owner, 2026-12-10).** Not run: shortlist ranks 1, 3, 4, 5. If reopened, start with rank 5
  (linear map from the decoder's own states to slot space), then a small arm where the decoder emits slots.

## 1. Answer

Written before the probe of section 0; the first bullet's "medium confidence" now reads: copying yes, derivation no.


- **Yes, for one use: compressing what the model itself produced** (its reasoning steps, an agent's old tool outputs)
  into slots, with the last steps kept as text. This family works at 7-8B scale today (1 to 4 points lost for ~70%
  fewer tokens in context) and every paper in it had to teach a model to both write and read the vectors. We already
  have both halves. Confidence: medium that it works here; high that it is the closest fit. Options 1 and 4.
- **No, for Coconut-style thoughts** (the decoder's own hidden state fed back as its next input). On pretrained
  models the gain over "no CoT" shrinks with size (Llama-3-8B: 42.2 to 43.6 on GSM8k), it trails text CoT on
  arithmetic from 1B up, and three 2026 analyses find shortcuts rather than reasoning. Our input channel was trained on
  **compressor** states, not on the decoder's own states, so it gives no proven head start. Confidence: medium-high.
  Option 2.
- **Reasoning over compressed documents is our real gap, and the literature agrees it is the weak spot of soft
  compression when the model was not trained on such questions.** Out of domain, reasoning sets lose several times
  more than lookup sets (xRAG, gist tokens, an independent PISCO test, our own MRQA split). In domain, the PISCO paper
  shows no extra loss. So the fix is training rows and reward, not a latent-reasoning module. Confidence: medium.
  Option 3.
- **A coprocessor (a second model that writes extra vectors for a frozen decoder to "think" with) is not worth an
  arm.** The original result needed 100,000 steps at batch 1,024; the 2025 follow-up found it "mostly adds compute"
  and ties a plain soft-prompt control on Qwen3-0.6B. Confidence: medium-high. Option 5.
- **Nobody has published the exact thing we could do**: a pretrained document compressor + its decoder reused to
  compress reasoning or agent steps. Two searches found none (not exhaustive). Closest: LightThinker / MemoSight (one
  model writes and reads), and three 2026 agent papers (a separate compressor writes slots for the agent).

## 2. Map of the field

| family | representative papers | what is latent | how trained | best evidence | known failure |
|---|---|---|---|---|---|
| hidden state fed back as input | Coconut 2412.06769; CODI 2502.21074; PCCoT 2506.18582; SIM-CoT 2509.20317; LOTUS 2606.31779 | the model's last-layer state becomes its next input embedding, for k steps | curriculum that swaps text steps for latent steps (Coconut); self-distillation from a text-CoT teacher (CODI); per-step decoder supervision (SIM-CoT, LOTUS) | LOTUS on Llama-3.2-3B: GSM8K 70.0 vs text CoT 71.5 | needs the curriculum (Coconut without it: 14.4 vs 16.5 no-CoT); collapses as latents grow; shortcuts |
| reasoning chain compressed to few vectors | CCoT 2412.13171; CoLaR 2505.16552; Heima 2501.19201; OneLatent 2602.13738; KaVa 2510.02312 | a short sequence of vectors standing for a long text chain | regress to the hidden states (or KV cache = stored attention keys and values) of the full chain | CoLaR: chain 53.3% shorter for −4.8% vs text CoT, four math sets | CCoT at 10×: 17.9 vs 31.5 full CoT (GSM8K, Llama-2-7B) |
| mixtures of word embeddings | Soft Thinking 2505.15778; Latent-SFT 2510.15522; CoT2 2505.23648; HRPO 2505.18454 | probability-weighted sum of vocabulary embeddings, stays near word space | none (Soft Thinking) or supervised / RL | Latent-SFT, DeepSeek-distilled Qwen-7B: MATH-500 79.8 vs 73.8 text CoT with 3.6× fewer steps | superposition collapses on pretrained models (2604.06374) |
| silent computation, no content | pause tokens 2310.02226; filler tokens 2404.15758; implicit CoT 2311.01460, 2405.14838; Quiet-STaR 2403.09629 | extra positions, or steps moved into the layers | pretrain + finetune with pauses; remove CoT tokens gradually | stepwise internalization: Mistral-7B > 50% GSM8K with no steps | pause tokens help only if also pretrained; filler tokens need dense supervision |
| helper model writes vectors for the reasoner | SoftCoT 2502.12134 / ++ 2505.11484; cache augmentation 2412.17747; System 1/2 follow-up 2510.00494; MemGen 2509.24704 | soft tokens from a second model or adapter, projected into the reasoner | train the projection / coprocessor only; reasoner frozen | cache augmentation, Gemma-2 2B frozen: GSM8K 21.4 → 31.4 with 64 vectors | follow-up: ties a soft-prompt control (Qwen3-0.6B GSM8K 38.6 vs 38.5) |
| model compresses its own text while generating | LightThinker 2502.15589; MemoSight 2604.14889; InftyThink 2503.06692 (text summaries); Compressed Context Memory 2312.03414 | finished steps replaced by a few slots (or a summary); the text is dropped from the cache | finetune on reasoning traces with slots inserted and an attention mask | MemoSight Qwen2.5-7B: 66.8 vs 68.8 uncompressed, peak tokens 1,202 vs 3,299 | numbers get lost (LightThinker's own case study) |
| latent memory for agents | LOHA 2609.31430; Coca-Cola 2611.06500; Mem-W 2605.09317; ASTC 2610.41291 (covered); MemGen | old tool outputs or trajectory segments as slots; actions and recent steps stay text | distil the full-context model's next-action distribution into the compressed view | LOHA, SWE-bench Verified, Qwen3-4B: 12.1% vs 14.5% resolved at 43% less context | gap grows when fewer recent steps stay raw |
| latent messages between models | Interlat 2511.09149; LatentMAS 2511.20639; Cache-to-Cache 2510.03215; HyLaMAS 2610.37779; survey 2606.05711 | hidden states or KV caches passed from one model to another | none (LatentMAS), or a small fuser / adapter | Cache-to-Cache: +3.1 to 5.4% over text messages, 2.5× faster | needs matched or aligned models; per-layer caches are large |

Surveys: [A Survey on Latent Reasoning](https://arxiv.org/abs/2507.06203) (Zhu et al., 2025) and
[Reasoning Beyond Language](https://arxiv.org/abs/2505.16782) (Chen et al., 2025; "horizontal" = extra latent tokens,
"vertical" = more computation through the layers). Both abstracts carry no numbers.

## 3. Established and contested

### 3.1 Established

1. **Latent CoT on a pretrained model needs step-level guidance.** Coconut without its curriculum is below no-CoT on
   GSM8k (14.4 vs 16.5) and at 52.4 on ProntoQA (vs 99.8). CODI's teacher, SIM-CoT's auxiliary decoder
   (+8.2 points on Coconut GPT-2, +3.0 on CODI Llama-3.1-8B) and LOTUS's per-step loss all add that guidance.
   Theory agrees: the learning signal for skipped steps decays exponentially on problems that cannot be shortcut
   ([2601.21576](https://arxiv.org/abs/2601.21576)); a curriculum is "theoretically necessary"
   ([2602.01148](https://arxiv.org/abs/2602.01148)).
2. **Latent CoT wins on search-like logic, loses on exact arithmetic.** Coconut GPT-2: ProsQA 97.0 vs text CoT
   77.5, but GSM8k 34.1 vs 42.9. Theory: a continuous thought can hold several search frontiers at once
   ([2505.12514](https://arxiv.org/abs/2505.12514)); [2602.01148](https://arxiv.org/abs/2602.01148) calls it an
   exploration / execution trade-off.
3. **A separate model's vectors can help a frozen reasoner a little.** Cache augmentation (+10.05 GSM8K, +4.70
   MMLU, +0.41 BBH on Gemma-2 2B) and SoftCoT (frozen helper + trained projection, five sets, no number in the
   abstract).
4. **Compressing one's own finished steps into slots costs 1 to 4 points at 7-8B.** LightThinker (Qwen 62.80 vs
   62.90, Llama 66.85 vs 71.25; peak tokens −70%), MemoSight (66.84 vs 68.78 Qwen; 66.38 vs 68.99 Llama; average of
   GSM8K, MMLU, GPQA, BBH). Both train on the 17k reasoning traces of Bespoke-Stratos-17k.
5. **For agents, the working recipe is "observations latent, actions and the last K steps as text"**, trained by
   distilling the full-context model's next action. LOHA: K = 3 gives 12.1% / 21.8% resolved vs 14.5% / 27.5%
   uncompressed (Qwen3-4B / SWE-Master-4B-RL), K = 8 gives 14.4% / 23.0%; under a 32K window the compressed agent
   resolves 21.1% vs 11.1%. Coca-Cola: 70-89% fewer tokens with better task scores on four QA sets (abstract).

### 3.2 Contested

1. **Does latent CoT match text CoT beyond GPT-2?** Against: Coconut's own appendix (Llama-3.2-3B 26.0 → 31.7,
   Llama-3-8B 42.2 → 43.6 over no-CoT); CODI in a third-party table trails text CoT by 5.7 points at 1B and 10.7 at
   3B on GSM8K (52.7 vs 58.4; 60.8 vs 71.5, LOTUS table 1); RL-trained latent models "still lag" on math
   ([2512.11816](https://arxiv.org/abs/2512.11816)); test-time sampling with reward models gives only marginal gains
   on Coconut ([2510.12167](https://arxiv.org/abs/2510.12167)). For: LOTUS (70.0 vs 71.5 at 3B), Latent-SFT (above
   text CoT at 1B, 3B and 7B, but its "latents" are mixtures of word embeddings), LLoCoT on code (63.6 vs 63.2 mean of
   HumanEval / MBPP, Qwen3-1.7B). **(ours)** The methods that close the gap keep the latent close to word space or
   supervise every step with text; none above 8B; no dedicated scaling study found.
2. **Do the latent tokens reason at all?** [2512.21711](https://arxiv.org/abs/2512.21711): Coconut tokens are
   insensitive to perturbation and the model exploits dataset artifacts on MMLU and HotpotQA.
   [2604.06374](https://arxiv.org/abs/2604.06374): superposition appears only in models trained from scratch; in
   finetuned pretrained models it collapses, because language pretraining makes the last layers commit to one token.
   [2602.00449](https://arxiv.org/abs/2602.00449): CODI keeps faithful intermediate states on short chains only.
   [2510.00494](https://arxiv.org/abs/2510.00494): latent subspaces overlap almost fully (.914 to .987).
3. **Does compression hurt multi-hop more than lookup?**

   | source | setting | lookup-type loss | reasoning-type loss |
   |---|---|---|---|
   | xRAG 2405.13792, Mistral-7B, 1 vector per document | not trained on reasoning data | TriviaQA 65.77 vs 65.88 raw (−0.1); NQ −3.6 | HotpotQA 34.05 vs 38.79 (−4.7); authors: "lags behind by a considerable gap" on HotpotQA and FactKG |
   | gist study 2412.17483, Llama-3.1-8B, 4× | continued pretraining only | MMLU-Pro −0.2; GSM8K +1.0 (question compressed) | BBH 59.2 vs 64.8 (−5.6); reasoning paths "span segments" |
   | Łajewska et al. 2503.19114, Mistral-7B, PISCO at ~21× | independent re-test, long noisy context | TriviaQA −5%; QuAC −1% | HotpotQA .318 vs .664 (−52%); gold paragraphs only: .589 vs .772 (−24%) |
   | PISCO paper 2501.16075, Mistral-7B, 16× | finetuned on these sets | NQ −.04; TriviaQA −.02; PopQA −.04 | HotpotQA −.03 (Llama: .00) |
   | **ours**, MRQA out of domain, rate 8 | finetune holds no text QA rows | BioASQ .88 vs .92; relation extraction .79 vs .90 | DROP .60 vs .78; DuoRC .55 vs .68; RACE .53 vs .68 |

   **(ours)** Reading: the extra loss on reasoning is real when the reader was never trained to compose over slots,
   and close to absent when it was. Two reported fixes, both training: outcome-based reinforcement learning on the
   reader ([Memorization-Utilization Gap](https://aclanthology.org/2026.acl-long.682/), ACL 2026: 16× compression,
   over 98% of full-context QA, matches full context on multi-hop, 7B and 32B) and a reader that walks compressed
   chunks with a working memory, trained end to end with RL ([2602.08382](https://arxiv.org/abs/2602.08382),
   RULER-HQA). Both are already cited in our reviews; decoder-only GRPO is round 2 of
   [training_plan.md](training_plan.md). Activation Beacon, AutoCompressors, ICAE, 500xCompressor and the original
   gist paper: I found no lookup-vs-reasoning split in them (not re-read for this review).
4. **Does a coprocessor add reasoning or only compute?** Liu et al. say reasoning (+10 GSM8K). Coda-Forno et al.
   (GPT-2, Qwen3-0.6B) rebuilt it: the co-finetuned version scores 31.5 on GPT-2 GSM8K vs 26.5 for plain soft
   embeddings but 34.1 for Coconut, and 38.6 vs 38.5 on Qwen3-0.6B; more latents do not help past about 8.

## 4. The options, one by one

What we own that the papers did not start with: (a) a compressor trained on millions of documents to write slots
at 8-16 tokens per slot; (b) a decoder whose LoRA reads vectors ~30× the norm of a word embedding; (c) a connector
that probes show is a linear map; (d) `AgentTrajCollator`, which already compresses individual steps with
probability `p_compress`; (e) the paired-NLL probe tooling of [connector_probe.md](connector_probe.md).

### Option 1: the model compresses its own reasoning into slots

- **Closest work.** LightThinker (Zhang et al., 2025): after each thought, a few "cache" tokens are written under an
  attention mask and the thought's text is dropped; thought-level beats token-level segmentation; 9 cache tokens
  per thought on Qwen. MemoSight (Liu et al., 2026): the same with a compression ratio (5 by default), **memory-token
  position ids interpolated across the step's span** (our spread layout, found independently), plus multi-token
  drafting; +3.9 points over LightThinker on Qwen. InftyThink (Yan et al., 2025): text summaries between reasoning
  segments, +3 to 11% on MATH500 / AIME24 / GPQA-diamond with Qwen2.5-Math-7B. CCoT: a LoRA module writes
  "contemplation" vectors at 10-20× and a second LoRA decodes the answer from them; inputs taken from layer L/2
  work best, not the last layer.
- **What we bring.** Those papers teach one model to write and read slots from 17k traces. We have a compressor
  with 5M documents of autoencoding behind it and a decoder that already continues text from slots (stage 1
  continuation task). The length-proportional budget answers LightThinker's stated limit (fixed cache size). A
  separate small compressor also means the big decoder never spends a forward pass on writing.
- **Risks.** (1) Numbers: LightThinker's failure case is a dropped number; our gap is numeric too (numeric answers
  .542 vs .795 on documents; the multitask finetune dropped ~60% of numeric ids on agent QA). (2) The compressor is
  a second forward pass per step; LightThinker's Llama run saved 1% time for 70% fewer peak tokens. (3) Reasoning
  text is not web text: stage 1 never saw equations or code.
- **Probe before training (inference only).** Held-out rows with a written reasoning chain (the Bespoke-Stratos-17k
  test split, or our own evidence-then-answer outputs on DROP / HotpotQA). Score the gold answer's NLL under the
  current text checkpoint in four arms, paired: (a) question + chain as text; (b) question + chain compressed by
  the existing compressor, 256-token chunks; (c) question only; (d) question + chain truncated to as many text
  tokens as (b) has slots. Report recovery = (c − b) / (c − a), split by "answer needs a number from the chain".
  Go if recovery > 0.5 and (b) beats (d).

### Option 2: Coconut-style continuous thoughts through our input channel

- **Closest work.** Coconut, CODI, SIM-CoT, PCCoT, LOTUS (section 2). Two details matter for us. CODI passes the
  fed-back state through a 2-layer MLP + LayerNorm before reuse; removing it costs 1.2 points (42.5 vs 43.7, GPT-2
  GSM8k). CCoT finds mid-layer states are better inputs than last-layer states.
- **What we bring.** A decoder that tolerates large off-vocabulary inputs, and a connector of the same shape as
  CODI's projection. That is all. **(ours)** The connector maps *compressor* last-layer states to slot space; the
  decoder's own last-layer states are a different distribution, and no paper tests whether a pre-trained soft-input
  channel eases Coconut training. SoftCoT is the nearest hint: a trained projection is enough for a frozen LLM to use
  a helper's soft tokens, so the channel is cheap to learn anyway and ours saves little.
- **Risks.** The contested points of 3.2 all apply: small gains at 8B, collapse with more latents, shortcuts. It
  does not touch our weakness (reading documents). n + 1 forward passes per training row.
- **Probe before training (inference only).** A refit-map probe, as in connector_probe: on held-out text chunks, run
  the 4B decoder base over the raw chunk, take its last-layer state at the positions the spread layout assigns to
  each slot, and fit a ridge map to the compressor's slots for that chunk (held-out R²). Then swap the real slots
  for the mapped decoder states and read the paired answer NLL. High R² and a small NLL cost = the decoder's own
  states can enter its slot channel, and a Coconut-style warm start exists. Low R² = close the option.

### Option 3: multi-hop and compositional reasoning over compressed documents

- **Closest work.** Section 3.2 item 3. Also relevant: xRAG's authors blame missing reasoning data in training;
  Łajewska et al. gain +23% relative on HotpotQA (gold paragraphs) by going from one vector per context to one per
  sentence with two-step pretraining, and measure entity preservation rising from ~13% to 50%; text-space
  compressors lose the bridge fact in 34-54% of bridge questions (2608.04569, search snippet only).
- **What we bring.** Question-free slots at 8 tokens per slot already avoid the one-vector bottleneck. Our own
  evidence: giving the compressed decoder room to write evidence then answer helped DROP on both sides (+.088
  compressed, +.056 uncompressed) but hurt narrative sets (MRQA overall .699 vs .718), and the finetune holds no
  text QA row at all.
- **Risks.** Two different losses hide behind "multi-hop": a hop's fact is missing from the slots (a compressor
  problem, stage 2) or both facts are readable but not combined (a decoder problem, finetune or RL). Training the
  wrong side is a null test (rule of [review_2026-11-18.md](review_2026-11-18.md)).
- **Probe before training (inference only).** A composition-gap test on MuSiQue (each question ships with its
  single-hop sub-questions and their answers) with 2-4 gold paragraphs as slots: judge accuracy on each sub-question
  and on the full question, compressed and uncompressed, paired. Gap = share of questions with every sub-question
  right but the full question wrong (the "compositionality gap" of Press et al. 2022, cited from memory). If the
  compressed gap equals the uncompressed one, the loss is in the slots; if larger, in the decoder. No GPU variant
  first: split the existing `text_hotpotqa_1500` result files by bridge vs comparison type.

### Option 4: compressed memory for agents and long traces

- **Closest work.** LOHA + anchored distillation (Zou et al., 2026): old observations as soft tokens, own turns
  and last K observations as text; the reader is trained by distilling the full-text model's predictions while
  anchoring plain-text behaviour. Coca-Cola (Liu et al., 2026): tool outputs as latent tokens, trained so that the
  next-action distribution matches the one under full observations. Mem-W (Zhang et al., 2026): one compressor for
  past trajectories and in-session segments, up to +30.0 on four GUI benchmarks (abstract). MemGen: a LoRA "weaver"
  writes 2-8 latent memory tokens into a frozen reasoner at RL-chosen points (ALFWorld, Qwen3-8B: 85.6 → 90.6 over
  GRPO). ASTC (covered in the November scan) is the training-free version on Qwen3.5.
- **What we bring.** `AgentTrajCollator` is this design minus three things the 2026 papers add: (1) it picks steps
  at random (`p_compress`) instead of "old observations only, last K raw"; (2) it trains on next-token loss, not on
  matching the full-context model's next action; (3) it does not separate observations from the agent's own turns.
  Our generic model already answers trajectory questions (agent QA .638) and slots = raw 16 frames on OpenEQA
  (48-52 vs 50.0), with the known finding that long compressed memory is barely exploited.
- **Risks.** Exact strings (ids, paths, numbers) are what agents need and what slots lose. LOHA still loses 2.4
  to 5.7 points of resolve rate at K = 3. Coca-Cola conditions the compression on the task and current reasoning;
  that is fine under the owner's rule only if document slots stay question-free and this applies to tool outputs.
- **Probe before training (inference only).** On `my_qa_fixed` with the existing agentic checkpoint: compress
  only steps older than the last K, K ∈ {0, 1, 3, 8, all raw}; paired judge / answer NLL, split by "answer is an
  id or number". Needs one flag in `scripts/eval_agent_qa.py` (it has none for recency today). The curve says how
  much of the loss the LOHA layout removes before any training.

### Option 5: the compressor as a coprocessor for a frozen decoder

- **Closest work.** Cache augmentation (Liu et al., ICML 2025): a copy of Gemma-2 2B reads the frozen model's KV
  cache and writes 4-64 latent embeddings; pause-token control 22.37 vs 26.76 on GSM8K at 32 vectors; trained on
  pretraining data for 100,000 steps. Coda-Forno et al. (2025): "mostly adds compute"; the co-trained variant
  with latents entering **as input embeddings** (exactly our interface) is the better one. SoftCoT / SoftCoT++: a
  frozen helper + trained projection; ++ perturbs the soft thoughts for test-time sampling.
- **What we bring.** PISCO is this architecture already: a second model writes input embeddings for the decoder.
  But our compressor adds information the decoder lacks (the document). A coprocessor adds none, only computation,
  and the evidence that computation alone helps is the weak part.
- **Risks.** Large pretraining cost for a gain that a soft-prompt control matched. Our decoder is LoRA-trained,
  not frozen, so the "drop-in for a frozen model" selling point does not apply.
- **Probe (free).** Read campaign qmem (the question written as slots of its own, armed 2026-12-10). If the
  question as slots scores the same as the question as text, extra slots that carry no new information add nothing
  for our decoder, and this option closes without a run.

### Option 6 (from the literature): slots as the message format between models

- **Closest work.** Interlat (agents pass last-layer states, then compress them: up to 24× faster, ACL 2026);
  LatentMAS (training-free, shared latent working memory: up to +14.6% accuracy, 70.8-83.7% fewer output tokens,
  nine benchmarks); Cache-to-Cache (a trained fuser merges KV caches); HyLaMAS (2610.37779, workshop paper):
  extends latent collaboration to **Qwen3.5 hybrid models** by sharing KV caches and the recurrent states of the
  linear-attention layers, 53-80% fewer decoded tokens, 1.16-2.78× faster than text messages.
- **What we bring.** A trained small-to-large channel (4B compressor to 9B decoder) at 8-16 tokens per slot,
  which the training-free methods cannot do across model sizes. A sub-agent's report compressed for an orchestrator
  is option 4 with another source. No separate probe: option 4's probe covers it.

## 5. Ranked shortlist

One variable per experiment. Probes first; an arm is run only if its probe passes. Effects are **(ours)**.

| rank | experiment | option | cost | control it needs | decides |
|---|---|---|---|---|---|
| 1 | Composition-gap test on MuSiQue + hop-type split of existing HotpotQA files | 3 | split: no GPU; test: 2 eval jobs + judge | the uncompressed decoder on the same questions and sub-questions | whether reasoning rows / decoder RL (training_plan round 2) or the slots are the place to spend; touches the known gap directly |
| 2 | Recovery probe: reasoning chain as text vs as slots vs absent vs truncated text | 1 | 4 forward-only jobs on ~1,000 rows, text checkpoint | question-only floor, raw-chain ceiling, equal-token truncated chain | whether our compressor already carries reasoning steps without training |
| 3 | Recency curve on agent QA: compress only steps older than the last K | 4 | one eval flag + 5 eval jobs | all-raw (`--mode base`) and all-compressed on the same questions; split by numeric / id answers | whether the LOHA layout fixes the agent-memory loss before any training |
| 4 | One finetune arm, only if 2 or 3 passes: `AgentTrajCollator` with "old steps compressed, last K raw", loss unchanged | 1, 4 | one finetune (agentic config size) + evals, 2 seeds | the same finetune with today's random `p_compress`; a no-compression finetune as ceiling; a drop-old-steps baseline | whether the layout alone is worth it; the distillation loss (next-action KL) is the next variable, parked |
| 5 | Refit-map probe: decoder's own states mapped into slot space | 2 | ridge fit + 2 forward-only jobs | real slots (ceiling), no slots (floor), a shuffled-chunk map | whether Coconut-style feedback has any warm start; expected outcome: close the option |

Not shortlisted: the coprocessor (option 5; read qmem instead), latent messages between agents (option 6; follows
from rank 3-4), any latent-CoT training on math benchmarks (off our problem, contested at our model size).

## 6. Open questions

1. **No paper reuses a document compressor for reasoning steps.** Whether autoencoding-trained slots keep the
   *state* of a derivation (running totals, which branch was taken) rather than its words is untested anywhere.
   Rank 2 is, as far as I found, a new measurement.
2. **Latent CoT above 8B, and on anything but GSM8K-style math, logic toys and code.** No scaling study found.
3. **Reasoning vs lookup under compression has no controlled test.** Every comparison in 3.2 item 3 mixes hop
   count with domain, context length and training data. A hop-count split (MuSiQue 2 / 3 / 4 hops) for a soft
   compressor was not found.
4. **Numbers.** LightThinker reports the loss as a case study, not a rate. Nobody measures numeric fidelity of
   compressed reasoning steps; our probes should split on it.
5. **Hybrid backbones.** Only HyLaMAS addresses linear-attention models (recurrent state must travel with the KV
   cache). LightThinker-style cache eviction on Qwen3.5 is untested: dropping tokens from the KV cache does not
   remove them from the recurrent state. An external compressor, as in our design, avoids the issue.
6. **Faithfulness.** Slots holding reasoning are not readable; our transcription probe (`probe_mem_recall.py`) is
   a ready audit that the latent-CoT papers lack (SIM-CoT and Heima add a decoder for this purpose).

## 7. Sources and how each was read

"paper" = full HTML text fetched; "abstract" = arXiv or ACL abstract page only. Both went through an automatic
page reader, so every number below should be re-checked in the PDF before it enters a paper of ours.

| id | paper (authors, year) | mechanism in one line | headline (model, benchmark) | read |
|---|---|---|---|---|
| [2412.06769](https://arxiv.org/abs/2412.06769) | Coconut (Hao et al., 2024) | last hidden state fed back as next input; staged curriculum | GPT-2: GSM8k 34.1 vs CoT 42.9; ProsQA 97.0 vs 77.5; Llama-3-8B 42.2 → 43.6 | paper |
| [2502.21074](https://arxiv.org/abs/2502.21074) | CODI (Shen et al., 2025) | one model is teacher (text CoT) and student (6 latents); L1 on hidden states at the answer prompt | GPT-2 GSM8k 43.7 (no-CoT 19.1); 3.1× shorter | paper; Llama numbers not in text |
| [2412.13171](https://arxiv.org/abs/2412.13171) | CCoT (Cheng and Van Durme, 2024) | LoRA writes contemplation vectors regressed on a subset of the chain's hidden states | Llama-2-7B GSM8K: .179 at 10× vs .315 full CoT, .089 none | paper |
| [2505.16552](https://arxiv.org/abs/2505.16552) | CoLaR (Tan et al., 2025) | predict merged embeddings of several tokens, sampled factor, then RL | +14.1% over latent baselines; chain −53.3% for −4.8% | abstract |
| [2502.12134](https://arxiv.org/abs/2502.12134), [2505.11484](https://arxiv.org/abs/2505.11484) | SoftCoT, SoftCoT++ (Xu et al., 2025) | frozen helper writes soft thoughts; trained projection into a frozen LLM; ++ diversifies them | five reasoning sets; no number in abstract | abstract |
| [2506.18582](https://arxiv.org/abs/2506.18582) | PCCoT (Wu et al., 2025) | latent thoughts updated in parallel (Jacobi iteration) | ~50% less training and inference time | abstract |
| [2509.20317](https://arxiv.org/abs/2509.20317) | SIM-CoT (Wei et al., 2025) | auxiliary decoder ties each latent to a text step, dropped at inference | +8.2 Coconut GPT-2; +3.0 CODI Llama-3.1-8B | abstract |
| [2502.03275](https://arxiv.org/abs/2502.03275) | Token Assorted (Su et al., 2025) | first steps replaced by discrete VQ-VAE codes, mixed randomly with text | no number in abstract | abstract |
| [2501.19201](https://arxiv.org/abs/2501.19201) | Heima (Shen et al., 2025) | multimodal CoT condensed to thinking tokens + an interpreter | no number in abstract | abstract |
| [2505.18962](https://arxiv.org/abs/2505.18962) | System-1.5 Reasoning (Wang et al., 2025) | early exit in depth and hidden-state reuse across steps | GSM8K = CoT finetune, 20× faster, −92.31% tokens | abstract |
| [2505.15778](https://arxiv.org/abs/2505.15778) | Soft Thinking (Zhang et al., 2025) | training-free: next input = probability-weighted mix of embeddings | up to +2.48 pass@1, −22.4% tokens | abstract |
| [2311.01460](https://arxiv.org/abs/2311.01460), [2405.14838](https://arxiv.org/abs/2405.14838) | Implicit CoT; stepwise internalization (Deng et al., 2023, 2024) | distil / gradually remove CoT tokens | GPT-2 99% on 9×9 multiplication; Mistral-7B > 50% GSM8K | abstract |
| [2310.02226](https://arxiv.org/abs/2310.02226) | Pause tokens (Goyal et al., 2023) | learnable delay tokens before the answer | 1B model: +18% EM SQuAD, +1% GSM8k; needs pretraining with pauses | abstract |
| [2404.15758](https://arxiv.org/abs/2404.15758) | Filler tokens (Pfau et al., 2024) | meaningless tokens replace CoT on algorithmic tasks | hard to learn, needs dense supervision | abstract |
| [2403.09629](https://arxiv.org/abs/2403.09629) | Quiet-STaR (Zelikman et al., 2024) | text rationale at every token, mixed in by a learned head | GSM8K 5.9 → 10.9; CommonsenseQA 36.3 → 47.2 | abstract |
| [2505.12514](https://arxiv.org/abs/2505.12514) | Reasoning by superposition (Zhu et al., 2025) | theory: 2-layer transformer, D continuous steps solve graph reachability | vs O(n²) discrete steps | abstract |
| [2505.23648](https://arxiv.org/abs/2505.23648) | CoT2 (Gozeten et al., 2025) | theory + supervision for continuous tokens tracking parallel traces | no number in abstract | abstract |
| [2505.18454](https://arxiv.org/abs/2505.18454) | HRPO (Yue et al., 2025) | learned gate mixes previous hidden state with sampled token; RL, no CoT data | no number in abstract | abstract |
| [2510.02312](https://arxiv.org/abs/2510.02312) | KaVa (Kuzina et al., 2025) | distil a compressed KV cache of the teacher's chain into latents | no number in abstract | abstract |
| [2510.15522](https://arxiv.org/abs/2510.15522) | Latent-SFT (Deng et al., 2025) | latent = mixture of word embeddings, induced by an encoder copy of the LLM | Qwen-7B (R1-distilled) MATH-500 79.8 vs 73.8, 3.6× shorter | paper |
| [2606.31779](https://arxiv.org/abs/2606.31779) | LOTUS (Fan et al., 2026) | looped passes over latent blocks, CE to gold CoT step per latent | Llama-3.2-3B GSM8K 70.0 vs CoT 71.5, CODI 60.8 | paper (appendix cut) |
| [2610.11472](https://arxiv.org/abs/2610.11472) | LLoCoT (Grau García et al., 2026) | 64 latent slots refined by a looped transformer, targets from a frozen VAE of the chain | Qwen3-1.7B code mean 63.6 vs 63.2 text CoT; first token 36× sooner | paper |
| [2602.13738](https://arxiv.org/abs/2602.13738) | OneLatent (Lv et al., 2026) | one latent token supervised by DeepSeek-OCR states of the rendered chain | 11× shorter output, −2.21% accuracy | abstract |
| [2602.10229](https://arxiv.org/abs/2602.10229) | Latent Thoughts Tuning (Liu et al., 2026) | latent = hidden state fused with vocabulary-space guidance | no number in abstract | abstract |
| [2512.21711](https://arxiv.org/abs/2512.21711) | Do Latent Tokens Think? (Zhang et al., 2025) | steering and shortcut tests on Coconut | exploits artifacts on MMLU, HotpotQA | abstract |
| [2604.06374](https://arxiv.org/abs/2604.06374) | Illusion of Superposition? (Rizvi-Martel et al., 2026) | logit lens + probing in three regimes | superposition only when trained from scratch | abstract |
| [2602.00449](https://arxiv.org/abs/2602.00449) | Do Latent-CoT Models Think Step-by-Step? (Liang and Pan, 2026) | mechanistic study of CODI on iteration tasks | faithful only on short chains | abstract |
| [2602.01148](https://arxiv.org/abs/2602.01148), [2601.21576](https://arxiv.org/abs/2601.21576) | Limits of latent CoT (Zou et al., 2026); CoT compression theory (Li et al., 2026) | exploration / execution trade-off; exponential signal decay; ALiCoT aligns latents to steps | ALiCoT 54.4× faster at CoT-level accuracy | abstract |
| [2510.12167](https://arxiv.org/abs/2510.12167), [2512.11816](https://arxiv.org/abs/2512.11816) | Inference-time scaling on Coconut (Wang et al., 2025); RL for latent thinking (Özeren and Aßenmacher, 2025) | sampling + reward models; GRPO on latent steps | marginal gains; still behind text CoT on math | abstract |
| [2412.17747](https://arxiv.org/abs/2412.17747) | Differentiable cache augmentation (Liu et al., 2024) | coprocessor reads frozen model's KV cache, writes latent embeddings | Gemma-2 2B GSM8K 21.38 → 31.43 (64 latents) | paper |
| [2510.00494](https://arxiv.org/abs/2510.00494) | System 1 and 2 communication (Coda-Forno et al., 2025) | rebuilds the coprocessor, frozen and co-finetuned | Qwen3-0.6B GSM8K 38.6 vs 38.5 soft-prompt control | paper |
| [2502.15589](https://arxiv.org/abs/2502.15589) | LightThinker (Zhang et al., 2025) | finished thought → cache tokens under a mask, text dropped | Qwen2.5-7B 62.80 vs 62.90, peak tokens −70% | paper |
| [2604.14889](https://arxiv.org/abs/2604.14889) | MemoSight (Liu et al., 2026) | memory tokens with interpolated positions + multi-token drafting | Qwen2.5-7B 66.84 vs 68.78; LightThinker 62.94 | paper |
| [2503.06692](https://arxiv.org/abs/2503.06692) | InftyThink (Yan et al., 2025) | short reasoning segments with text summaries in between | +3-11% MATH500 / AIME24 / GPQA-diamond | abstract |
| [2312.03414](https://arxiv.org/abs/2312.03414) | Compressed Context Memory (Kim et al., 2023) | conditional LoRA folds growing KV context into a small memory | full-context quality at 5× smaller memory | abstract |
| [2509.24704](https://arxiv.org/abs/2509.24704) | MemGen (Zhang et al., 2025) | RL trigger + LoRA weaver write latent memory into a frozen reasoner | Qwen3-8B ALFWorld 85.60 → 90.60 | paper (first 2/3) |
| [2609.31430](https://arxiv.org/abs/2609.31430) | LOHA + anchored distillation (Zou et al., 2026) | old tool observations as soft tokens, actions and last K raw | SWE-bench Verified Qwen3-4B 12.1% vs 14.5%, context −43% | abstract |
| [2611.06500](https://arxiv.org/abs/2611.06500) | Coca-Cola (Liu et al., 2026) | tool outputs as latent tokens, next-action distribution preserved | tokens −70 to −89%, runtime −24 to −56% | abstract |
| [2605.09317](https://arxiv.org/abs/2605.09317) | Mem-W (Zhang et al., 2026) | trajectory-to-latent compressor for GUI agents | up to +30.0, four benchmarks | abstract |
| [2511.09149](https://arxiv.org/abs/2511.09149), [2511.20639](https://arxiv.org/abs/2511.20639), [2510.03215](https://arxiv.org/abs/2510.03215), [2610.37779](https://arxiv.org/abs/2610.37779), [2606.05711](https://arxiv.org/abs/2606.05711) | Interlat (Du et al.); LatentMAS (Zou et al.); Cache-to-Cache (Fu et al.); SelectKV / HyLaMAS (Liao et al.); survey (Liu) | latent messages between models | see option 6 | abstract |
| [2405.13792](https://arxiv.org/abs/2405.13792), [2412.17483](https://arxiv.org/abs/2412.17483), [2503.19114](https://arxiv.org/abs/2503.19114), [2501.16075](https://arxiv.org/abs/2501.16075) | xRAG; gist study; Łajewska et al. 2025; PISCO | soft compression, re-read for lookup vs reasoning | table in 3.2 | paper |
| [ACL 2026 long 682](https://aclanthology.org/2026.acl-long.682/), [2602.08382](https://arxiv.org/abs/2602.08382) | Memorization-Utilization Gap (Ting et al.); compressed memory + RL reader (Chen et al.) | RL on the reader of compressed context | > 98% of full-context QA at 16×; RULER-HQA | abstract |

**Could not verify (do not cite as fact):**

- Coconut on Llama-3.2-1B "33.2 vs 58.4 text CoT" (GSM8K): seen in a search snippet about the LOTUS appendix, which
  my fetch cut off. UNVERIFIED.
- CODI's own Llama-3.2-1B accuracy: the text gives only "90% of CoT"; the 52.7 / 60.8 figures are LOTUS's
  reproduction.
- The name "LycheeMemory" for 2602.08382: from a search snippet and our November scan; the abstract does not carry it.
- "Relevant but Incomplete" (2608.04569, bridge fact lost in 34-54% of cases) and PReM (2607.14327): search
  snippets only. UNVERIFIED.
- Press et al. 2022 (compositionality gap, 2210.03350): cited from memory, not fetched. UNVERIFIED.
- Activation Beacon, gist tokens, AutoCompressors, ICAE, 500xCompressor: not re-read; ids from our earlier reviews.
  The statement "no lookup-vs-reasoning split" is a search result, not a full-text check.
- Benchmarks and model names behind the abstract-only headlines of LatentMAS, Cache-to-Cache, Interlat, Mem-W,
  Coca-Cola, SoftCoT, PCCoT, HRPO, KaVa.
- Seen in search results, not opened: 2607.09698 (latent CoT as dynamical systems), 2601.21358, 2604.04902,
  2602.08783, 2606.16222, 2607.18264, 2610.06666, 2602.06584, 2608.13570, StateBridge 2608.13317.
- "No published work reuses a pretrained document compressor + decoder for latent reasoning": two searches, not a
  systematic citation crawl of Coconut and CCoT.
