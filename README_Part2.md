# Part 2 · HDFS log anomalies

## Reproduce on Windows

Use Python 3.12 and VS Code with Jupyter. Open the extracted folder and run in Command Prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements_part2.txt
```

Download [HDFS_v1.zip](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1) and extract the three files below under data/preprocessed/. The reference run used the [archive mirror](https://huggingface.co/datasets/YvanCarre/Loghub_dataset) with the same MD5 as Zenodo, 76a24b4d9a6164d543fb275f89773260.

- Event_traces.csv
- anomaly_label.csv
- HDFS.log_templates.csv

Open part2_logs.ipynb and select the .venv interpreter. Run all cells once in order to reproduce. For defence use the saved outputs and weights. Running the training cell alone continues from current weights. Recreate the model and optimizer before a fresh training demonstration and use validation only.

## Person 3

Merge the models/ folder without removing the URL models. Copy hdfs_predict.py beside predict.py. For an input DataFrame named df use the following branch.

```python
from hdfs_predict import score_logs
if 'events' in df.columns:
    df = score_logs(df)
```

The function preserves row order and columns. It accepts space-separated event IDs or bracketed lists like [E5,E22,E9]. Unseen IDs use index 1. It returns sigmoid scores and binary alerts using the saved validation threshold. Weighted loss means scores are ranking signals and may be poorly calibrated as probabilities.

For a local check with the separate test file, run the following command.

```bat
.venv\Scripts\python hdfs_predict.py data\hdfs_20.csv data\check.csv
```

Use the team's combined predict.py for the required Part 3 screenshots. The complete test file is data/hdfs_test_blocks.csv. The 20 rows come from pandas sample(n=20, random_state=42). Keep data/ private and out of Git and Moodle. Merge .gitignore and requirements with the shared versions. The baseline column order is in models/count_threshold.json. PR-AUC here is sklearn average precision. Confirm the same definition with Person 1.

Commit the reviewed work under your own account. Use git log -1 --oneline after committing for the actual contribution hash. No team commit is included. Disclose AI assistance with implementation, execution and drafting according to course rules.
