# Test a music retrieval profile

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

[Model Improvement Lab](https://github.com/biscet/Model-Improvement-Lab)

## Use the SBS profiles

Supply the dataset directory that contains `profiles/`. Core encoder banks live in `encoder_bank/` next to `items.jsonl` and `triplets.jsonl`. The bank filenames for `mert-mixed` and `music-clap` are `mert_mixed.npz` and `music_clap.npz`. The MuQ bank and its melody comparisons come from `extensions/meertens_field/`. Each encoder's identity, revision and dimension come from `profiles/<profile>.json`. Keep the bank receipt (`provenance*.json` or `muq.json`) with the corresponding NPZ. The evaluator checks the encoder revision and bank digest.

The baseline L2-normalizes each embedding, then ranks by squared Euclidean distance. This gives the same order as cosine similarity. For a fitted head, distance is `sum(w * (a - b)**2)` on these unit vectors. A distance tie within `1e-8` gets half credit. For `overall`, the reference pair must be shortest among all three pairs. Tied shortest pairs share one point. `rows` counts test rows. `units` counts scored decisions after grouping by listener judgment. The head must match the profile and axis, encoder revision, and SHA-256 digests of the bank and both manifests.

The `hybrid` profile reads `profiles/hybrid_features.npz`, `profiles/hybrid_protocol.json` and `profiles/hybrid_fit.json`. Each candidate gets `w_clap/(20 + rank_clap) + w_mert/(20 + rank_mert)`. The default weights are one each. `--weights` accepts a Model Improvement Lab RRF head for the same feature archive and axis. The test compares the judged pair within each fixed list. Ties within `1e-12` get half credit, and each comparison group has equal weight in the reported accuracy. Its win, loss and tie counts are counts of rows.
