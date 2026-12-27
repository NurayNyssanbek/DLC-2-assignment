# DLC Assignment 2: Operation Night Shift

Two detectors for a SOC: a character-level CNN for phishing URLs and a GRU for abnormal HDFS log blocks, plus `predict.py`, which scores new data with both. Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed 42.

## Setup
```
python -m pip install -r requirements.txt
```
On Windows write `py` instead of `python`. Part 2 was originally run with the older versions in `requirements_part2.txt`; its saved GRU gives the same scores with the versions above.

## Data (not in Git)
Put these files into `data/`:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | UCI, dataset 967 |
| `preprocessed/Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | Loghub HDFS_v1, see `README_Part2.md` |
| `url_splits.csv` | shared domain split, built by `part1_phishing.ipynb` if missing |
| `hdfs_test_blocks.csv` | test blocks of Part 2, needed for Part 3 |

## Run order
| Step | Notebook | Part |
|---|---|---|
| 1 | `part1_2_baseline.ipynb` | 1.2 split check, TF-IDF baseline, format check |
| 2 | `part1_phishing.ipynb` | 1.1 exploration, 1.3 CNN and test table |
| 3 | `part2_logs.ipynb` | 2.1 to 2.4 logs, count baseline, GRU |
| 4 | `part3_handover.ipynb` | 1.4 red team, 3.1 `predict.py`, 3.2 forecast and CISO brief |

Step 1 needs `data/url_splits.csv`. If it is missing, run the first cells of step 2 (up to the split) first.

## Score new data
```
python predict.py input.csv output.csv
python predict.py --url "https://www.example.com"
```
The CSV needs a column `url` or a column `events` (for example `E5 E22 E5 E11 E9`). The output has two more columns: `score` (0 to 1) and `alert` (0 or 1, threshold from validation).

URLs are treated as text only and are never opened.
