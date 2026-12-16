# Grinsztajn tabular benchmark, numerical features (35 datasets)

Source: https://huggingface.co/datasets/inria-soda/tabular-benchmark (folders `reg_num` and `clf_num`).
Moved here on 2026-12-16 from the QuantizeMath repository (branch `claude/elegant-sagan-r990hq`, folder `data/`),
byte for byte.

- `reg_num.zip`: 19 regression CSVs.
- `clf_num.zip.part00..02`: 16 classification CSVs. The zip is 259 MB, so it is split to stay under GitHub's
  100 MB file limit. SHA-256 of the rejoined `clf_num.zip`:
  `6ffcbb2c5cbb00f82f8db729845450db99837bbea9dbf975d1b0de63f7fedf50`.
- `SHA256SUMS`: checksums of the stored files. Each CSV is also checked against `benchmark/protocol.py`.

`bash scripts/setup_data.sh` extracts everything into `data/grinsztajn/` (ignored by git). By hand:

```bash
cat datasets/grinsztajn_num/clf_num.zip.part* > clf_num.zip && unzip clf_num.zip -d data/grinsztajn
unzip datasets/grinsztajn_num/reg_num.zip -d data/grinsztajn
```

Windows: `copy /b clf_num.zip.part00+clf_num.zip.part01+clf_num.zip.part02 clf_num.zip`.
