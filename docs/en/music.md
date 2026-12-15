# Test a music retrieval profile

## SBS Music Benchmark

For the bundled [Aria 1.1 example](../../examples/aria-sbs/README.md), run `oborolabs aria-report examples/aria-sbs/test-results.json` in the checkout. The command accepts the native Aria 1.1 `test-results.json` or the smaller example. It checks the dataset revision, split, 12 denominators, per-attribute accuracies, macro scores, gallery sizes, hit counts and consistency of median rank and MRR. Each `full_minus_lite` value uses its metric's own units. Aggregate counts alone cannot recover individual rankings or verify how a model was trained.

### Score saved predictions

Use the four files under `jsonl/` from [SBS Music Benchmark](https://huggingface.co/datasets/oboro-ai/SBS-Music-Benchmark/tree/08c58369b26fece27d3b93fbb3876086d47db051). The CLI checks their SHA-256 digests. The SBS-Music-Training profiles used by `music-test` have different task definitions. Keep recordings, predictions and checkpoints outside the repository.

```bash
oborolabs sbs-score ../SBS-Music-Benchmark ../predictions
```

Both commands work offline with base Python 3.11+. For a complete replay, provide all three [prediction files](https://huggingface.co/datasets/oboro-ai/SBS-Music-Benchmark/blob/08c58369b26fece27d3b93fbb3876086d47db051/PROTOCOL.md#prediction-files) for one edition. Each line must have one unique benchmark `id`. Row order is arbitrary.

| File | Required predictions |
| --- | --- |
| `triplets.jsonl` | All 3,594 triplets with `global` and `specialist`. Each holds two finite similarities in positive, negative order. A tie counts as a miss. |
| `captions.jsonl` | 345 captions ranked against the 2,095 recordings with `in_caption_gallery`. |
| `tags.jsonl` | 1,151 tag queries ranked against all 2,413 recordings. The first valid target counts. |

A retrieval row can supply `ranked_ids` with each candidate exactly once, or `rank` and `top5`. For compact rows the scorer checks the top five, then trusts later ranks. Full rankings allow an independent check of every rank. The JSON output contains aggregate scores only.

For fresh predictions, use [Aria 1.1](https://huggingface.co/oboro-ai/Oboro-Aria-1.1) in a separate Python 3.12 environment with its requirements, PyArrow and the complete benchmark including audio. From the model directory run the following command. Use `lite/model.safetensors` and a separate output directory for Lite.

```bash
python tools/predict_sbs.py --root ../SBS-Music-Benchmark --weights model.safetensors --out ../predictions --full-rankings
```

## CLAP-SBS

Run `oborolabs clap-report examples/clap-sbs/test-results.json` in the repository root to reproduce the [published comparison](../../examples/clap-sbs/README.md) with the standard library. The command accepts the aggregate `test-results.json` from [Improvement Lab](https://github.com/biscet/ImprovementLab/blob/main/docs/clap-sbs.md) or `clap-test`. It checks the split declarations, denominators, profile assignments and scores. It cannot verify training history from aggregate counts.

### Replay from recordings

Use a separate Python 3.12 environment. Set the following variables to **local directories** containing the linked revisions. Materialize the files locally, including large files tracked by Git LFS. Keep the datasets and weights outside the checkout. Use a standalone copy of the audio, for example with `hf download --local-dir`. The loader rejects cache symlinks pointing outside the dataset directory.

| Variable | Required files |
| --- | --- |
| [`SBS`](https://huggingface.co/datasets/oboro-ai/SBS-Music-Training/tree/faa55a18bb9a6e6ec786325f43500bb2758563cc) | `library.jsonl`, `profiles/{clap.json,text_pairs.jsonl,audio_triplets.jsonl}` and the test audio at its original relative paths |
| [`BASE`](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a) | LAION CLAP HTSAT unfused with `pytorch_model.bin`, configuration and tokenizer |
| [`OBORO`](https://huggingface.co/oboro-ai/Oboro-CLAP-SBS/tree/cef66b92182463924537329010e2ebef607dd933) | Transformers bundle with both safetensors files, `profiles.json`, `sha256.json`, configuration, preprocessor and tokenizer |

```bash
python -m pip install '.[clap]'
oborolabs clap-test "$SBS" --base "$BASE" --model "$OBORO" --device cuda --batch-size 24 --progress > ../clap-test.json
oborolabs clap-report ../clap-test.json
```

Choose a fresh output filename. The optional `--progress` flag prints profile names and recording counts to stderr, keeping the JSON separate. For CPU, omit `--device cuda`. The default audio batch size is 24. Reduce it to limit peak memory. For CUDA, install a compatible PyTorch 2.8 build. The CUDA run enables TF32 where available. Hardware and batch size can affect close rankings.

`clap-test` checks the pinned manifests, model files and each test recording by SHA-256. It reads no saved measurements or training caches. The models share the same 48 kHz mono center crops, with CLAP repeat padding and float16 log-mel features held in memory. Inference uses float32 inputs. The command prints only aggregate measurements, checkpoint steps and digests. Both CLAP commands work offline.

- **Audio** uses a strict positive cosine margin on every test triplet. Ties score zero. Both orientations of an `overall` judgment count separately. The macro average weights each criterion equally. Routing replaces only `drum_timbre` and `instrument` with their preselected profiles.
- **Text** counts each distinct trimmed query once. A hit means that at least one labeled recording appears in the first five results from the full captioned test gallery. All 506 free-form descriptions belong to the new-query group in this revision.
- **Report** rates are fractions. Fields ending in `_change_pp` give percentage-point changes from LAION. The composite `score` is the mean of text Hit@5 and audio macro accuracy for each full model. Specialists have no text score.

## MuQ caption retrieval

Use the held-out caption bank exported for [Model Improvement Lab](https://github.com/biscet/ImprovementLab) and the adapter selected on validation. Both commands run offline with NumPy. They reuse frozen vectors and need no audio, GPU or model download.

```bash
python -m pip install '.[music]'
oborolabs muq-test test.npz
oborolabs muq-test test.npz --adapter best.npz
```

Both NPZ files carry scalar strings `model=OpenMuQ/MuQ-MuLan-large`, `revision=2e01c796b71dca71b45251384c04cd7b237c9020` and `protocol=sbs-caption-v1`. Save strings as NumPy Unicode and matrices as float32. Pickled arrays are disabled.

| File | Additional fields |
| --- | --- |
| `test.npz` | `split=test`, `audio[N,512]`, `text[Q,512]`, unique `audio_ids[N]` and one matching `target_ids[Q]` entry per caption. Several captions can point to the same song. |
| `best.npz` | `kind=muq-text-residual-v1`, `down[512,r]`, `up[r,512]`, integer `step` (zero allowed) and the training and validation bank digests `train_sha256`, `validation_sha256`. |

The test L2-normalizes each embedding. For the adapter it replaces only the text vector `t` with `normalize(t + (t @ down) @ up)`. It ranks the entire gallery by descending cosine, keeping bank order on ties. The JSON reports hit counts and fractions at 1, 5 and 10, mean reciprocal rank (MRR) and SHA-256 digests. With an adapter, `change_pp` gives hit-rate changes in percentage points, `mrr_change` gives the MRR difference and the paired counts track changes in target rank.

Compare runs on the same bank. The [SBS adaptation split](https://huggingface.co/datasets/oboro-ai/SBS-Music-Training/blob/faa55a18bb9a6e6ec786325f43500bb2758563cc/profiles/caption_adaptation/validation.json) reserves 345 of 506 captions for testing. The others serve training or validation. The command checks declared metadata and rejects identical bank hashes. Verifying artist separation and the source embeddings requires the original export records.

### Optional local reranking

To rerank the first five adapted results, export the covariance once from the original training bank. Use a fresh output path and the same adapter for both commands.

```bash
python -m bench.muq_rerank train.npz --adapter best.npz --output tags.npz
oborolabs muq-test test.npz --adapter best.npz --tag-covariance tags.npz
```

The exporter reads `auxiliary_text` from the training split. It saves the population covariance of normalized training tag embeddings as a 512 × 512 float64 matrix. The NPZ also carries the model, revision, protocol, `kind=muq-tag-covariance-v1` and SHA-256 digests of the training bank, adapter and matrix. The evaluator checks the digests, symmetry and positive semidefiniteness. No tag text or identifiers are needed.

With the flag, `reranked` contains separate metrics and `tag_covariance_sha256` identifies the statistics file. The original `baseline` and `adapted` metrics stay unchanged. For each of the top five tracks, the scorer adds half the difference between average audio similarity to the gallery and to its ten nearest neighbors, plus a quarter of the average query similarity of its three nearest neighbors. It subtracts the standard deviation of that track's similarity to training tags. The track itself is excluded from its neighborhood. Only the order within the first five can change, so Hit@5 and Hit@10 stay fixed.

## Saved embeddings and rankings

`music-test` reads audio embeddings or saved candidate ranks. A test records whether a query is closer to its labeled positive than to the distractor for the chosen feature. The denominator is the number of held-out decisions for that feature.

## Run with your own encoder

Install OboroLabs with `python -m pip install '.[music]'`. Prepare these four files under one dataset directory.

| File | Contents |
| --- | --- |
| `profiles/custom.json` | Encoder metadata, for example `{"profile":"custom","id":"my-encoder","revision":"1","dimension":512}`. Each vector must have this many coordinates. |
| `encoder_bank/custom.npz` | A NumPy archive containing `ids`, a one-dimensional string array, and `vectors`, a floating-point matrix in the same row order. Every item must appear exactly once and have a finite, nonzero vector. |
| `items.jsonl` | One JSON object per item, e.g. `{"id":"clip-01","split":"test"}`. Allowed splits are `train`, `validation` and `test`. Keep alternate windows or renders of one recording together when assigning splits. |
| `triplets.jsonl` | One labeled comparison per line, e.g. `{"split":"test","axis":"melody","anchor":"clip-01","positive":"clip-02","negative":"clip-03"}`. Each ID must belong to the row's split. Add a stable `comparison_id` for the `overall` listener judgment. |

```bash
oborolabs music-test /path/to/data --profile custom --axis melody
oborolabs music-test /path/to/data --profile custom --axis melody --weights melody.json
```

To try both commands with a generated bank, run the following in a fresh Model Improvement Lab checkout, using the Python environment where you installed the music extra. Keep the newly created data directory for both commands. The eight held-out comparisons exercise the file format and scoring logic.

```bash
python examples/music_fixture.py music-example
python coach.py music train --dataset music-example --profile custom --axis melody --output melody.json
oborolabs music-test music-example --profile custom --axis melody --weights melody.json
```

[Model Improvement Lab](https://github.com/biscet/ImprovementLab/blob/main/docs/music-retrieval.en.md)

## Use the SBS profiles

Supply the dataset directory that contains `profiles/`. Core encoder banks live in `encoder_bank/` next to `items.jsonl` and `triplets.jsonl`. The bank filenames for `mert-mixed` and `music-clap` are `mert_mixed.npz` and `music_clap.npz`. The MuQ bank and its melody comparisons come from `extensions/meertens_field/`. Each encoder's identity, revision and dimension come from `profiles/<profile>.json`. Keep the bank receipt (`provenance*.json` or `muq.json`) with the corresponding NPZ. The evaluator checks the encoder revision and bank digest.

The baseline L2-normalizes each embedding, then ranks by squared Euclidean distance. This gives the same order as cosine similarity. For a fitted head, distance is `sum(w * (a - b)**2)` on these unit vectors. A distance tie within `1e-8` gets half credit. For `overall`, the reference pair must be shortest among all three pairs. Tied shortest pairs share one point. `rows` counts test rows. `units` counts scored decisions after grouping by listener judgment. The head must match the profile and axis, encoder revision, and SHA-256 digests of the bank and both manifests.

The `hybrid` profile reads `profiles/hybrid_features.npz`, `profiles/hybrid_protocol.json` and `profiles/hybrid_fit.json`. Each candidate gets `w_clap/(20 + rank_clap) + w_mert/(20 + rank_mert)`. The default weights are one each. `--weights` accepts a Model Improvement Lab RRF head for the same feature archive and axis. The test compares the judged pair within each fixed list. Ties within `1e-12` get half credit, and each comparison group has equal weight in the reported accuracy. Its win, loss and tie counts are counts of rows.
