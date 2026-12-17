#!/usr/bin/env bash
# Runs every experiment and analysis reported in the paper.
# Set M4, M8, M14, MQ25, MO, MH and MG to local copies of the model revisions listed in README.md.
set -euo pipefail
cd "$(dirname "$0")/code"
R=../results
mkdir -p $R/stage9 $R/stage11 $R/stage12 $R/stage13 $R/explore12 $R/explore15

# Model comparison: seven models, 200 items, seed 10.
for m in q4:$M4 q8:$M8 q14:$M14 q25:$MQ25 olmo:$MO her:$MH gra:$MG; do
  python kv_stage11.py --model ${m#*:} --n 200 --seed 10 --out $R/stage11/s11_${m%%:*}.jsonl
done
python analyze_stage11.py --main $R/stage11/s11_q4.jsonl $R/stage11/s11_q8.jsonl $R/stage11/s11_q14.jsonl \
  $R/stage11/s11_olmo.jsonl $R/stage11/s11_her.jsonl $R/stage11/s11_q25.jsonl $R/stage11/s11_gra.jsonl \
  --out $R/stage11/s11_summary.json > $R/stage11/s11_summary.txt
python explore13_abs_table.py $R/stage11/s11_summary.json > $R/stage11/explore13_abs_table.md
python explore14_classify.py $R/stage11/explore13_abs_table.md > $R/stage11/explore14_classify.md

# Replication: Qwen3-8B, 200 items, seed 9.
python kv_stage9.py --model $M8 --n 200 --seed 9 --out $R/stage9/s9_Q.jsonl
python analyze_stage9.py --main $R/stage9/s9_Q.jsonl --out $R/stage9/s9_summary.json > $R/stage9/s9_summary.txt

# Band selection scan (40 items, seed 12) and single-layer scan (same items, layers 16-27).
python explore12_layers.py --model $M8 --n 40 --seed 12 --band 4 --out $R/explore12/q8.jsonl
python explore12_layers.py --model $M14 --n 40 --seed 12 --band 4 --out $R/explore12/q14.jsonl
python explore12_layers.py --model $M8 --n 40 --seed 12 --band 1 --lo 16 --hi 28 --out $R/explore12/q8_fine.jsonl

# Four-layer band scan of Figure 4: 200 items, seed 15.
python explore12_layers.py --model $M8 --n 200 --seed 15 --band 4 --out $R/explore15/q8.jsonl
python explore12_layers.py --model $M14 --n 200 --seed 15 --band 4 --out $R/explore15/q14.jsonl

# Carrier confirmation on new items: seed 13. The short check reproduces the first scan items.
python kv_stage12.py --model $M8 --band 20-23 --ctrl 8-11 --n 2 --seed 12 --check --out $R/stage12/smoke_q8.jsonl
python cmp_smoke12.py $R/stage12/smoke_q8.jsonl $R/explore12/q8.jsonl
python kv_stage12.py --model $M8 --band 20-23 --ctrl 8-11 --n 200 --seed 13 --out $R/stage12/q8.jsonl
B14=$(python select_band12.py $R/explore12/q14.jsonl)
python kv_stage12.py --model $M14 --band $B14 --ctrl 8-11 --n 200 --seed 13 --out $R/stage12/q14.jsonl
(cd $R/stage12 && python ../../code/analyze_stage12.py --targets quit,qr q8.jsonl && mv stage12_summary.json stage12_summary_q8.json)
(cd $R/stage12 && python ../../code/analyze_stage12.py --targets quit q14.jsonl && mv stage12_summary.json stage12_summary_q14.json)

# Band comparison in Qwen3-14B: layers 20-23 against 24-27, seed 14.
python kv_stage12.py --model $M14 --band 20-23 --ctrl 24-27 --n 2 --seed 12 --out $R/stage13/smoke_q14.jsonl
python cmp_smoke13.py $R/stage13/smoke_q14.jsonl $R/explore12/q14.jsonl
python kv_stage12.py --model $M14 --band 20-23 --ctrl 24-27 --n 200 --seed 14 --out $R/stage13/q14.jsonl
(cd $R/stage13 && python ../../code/analyze_stage13.py q14.jsonl)

# Figures and tables.
cd ../figures
python make_all.py
