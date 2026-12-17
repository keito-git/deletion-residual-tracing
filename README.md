# Deletion Residual Tracing

Code and per-item model outputs for the paper "Deletion Residual Tracing: Locating What Survives Record Deletion in the Key-Value Cache of Large Language Models".

Deletion Residual Tracing (DRT) replaces the cached states of a record with those of a neutral reference, reads several choices and reports from the same edited cache, and resets or retains bands of layers to locate the carrier of the effect that remains.

## Requirements

- Python 3.10 and the packages in `requirements.txt`.
- One GPU. The experiments in the paper were run on a single GPU with 96 GB of memory.

Models (Hugging Face Hub, with the revisions used in the paper):

| Model | Revision |
|---|---|
| Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c |
| Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| Qwen/Qwen3-14B | 40c069824f4251a91eefaf281ebe4c544efd3e18 |
| Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 |
| allenai/OLMo-2-1124-7B-Instruct | 470b1fba1ae01581f270116362ee4aa1b97f4c84 |
| NousResearch/Hermes-3-Llama-3.1-8B | 896ea440e5a9e6070e3d8a2774daf2b481ab425b |
| ibm-granite/granite-3.1-8b-instruct | 4009206d5fc95d2e65a7b7633e159d6e97e25d35 |

## Layout

- `code/kv_splice_pilot.py`, `code/kv_posctrl.py`, `code/kv_stage3.py`, `code/kv_stage8.py`, `code/kv_stage9.py`: model loading, context construction, record generation, readouts and KV splicing.
- `code/kv_stage11.py`: model comparison (total effect and residual for every model and readout).
- `code/explore12_layers.py`: layer-band scans (four-layer bands and single layers).
- `code/kv_stage12.py`: carrier-band tests on new items (drop, keep, attention blocking, keys only, values only).
- `code/analyze_*.py`, `code/select_band12.py`, `code/explore13_abs_table.py`, `code/explore14_classify.py`: estimates, bootstrap intervals, band selection and classification.
- `code/cmp_smoke12.py`, `code/cmp_smoke13.py`: check that a short run reproduces the scores of the scan items.
- `figures/make_all.py`: builds the result figures (Figures 3-6) and every generated table of the paper from `results/`. The two schematic figures are not included.
- `results/`: per-item model outputs and summaries of the runs listed below.

## Names used in the code

| Code | Paper |
|---|---|
| `quit`, `qr`, `del` | stop choice, stop rating, delegation choice |
| `c3`, `c` | reliability judgment, contingency rating |
| `own`, `0` | unedited cache, record-only deletion |
| `drop`, `keep`, `block` | band reset, band retention, attention blocking |
| `dropK`, `dropV` | key-only reset, value-only reset |
| `B`, `C` | the two bands of a run (carrier and control band, or layers 20-23 and 24-27) |

## Running

The figures and tables can be rebuilt from the stored outputs without a GPU:

```
python figures/make_all.py
```

To repeat the experiments, set `M4`, `M8`, `M14`, `MQ25`, `MO`, `MH` and `MG` to local paths of the models above, then run

```
bash run_all.sh
```

The script overwrites the outputs in `results/` and then builds the figures and tables in `figures/`.

| Run | Models | Items | Seed | Output |
|---|---|---|---|---|
| Model comparison | 7 models | 200 | 10 | results/stage11 |
| Replication | Qwen3-8B | 200 | 9 | results/stage9 |
| Band selection scan | Qwen3-8B, Qwen3-14B | 40 | 12 | results/explore12 |
| Single-layer scan | Qwen3-8B | 40 | 12 | results/explore12/q8_fine.jsonl |
| Four-layer band scan | Qwen3-8B, Qwen3-14B | 200 | 15 | results/explore15 |
| Carrier confirmation | Qwen3-8B, Qwen3-14B | 200 | 13 | results/stage12 |
| Band comparison | Qwen3-14B | 200 | 14 | results/stage13 |

## License

MIT
