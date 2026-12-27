"""Score new URLs or HDFS log blocks with the saved models (Part 3.1).

    python predict.py input.csv output.csv      CSV with a column "url" OR a column "events"
    python predict.py --url "https://www.example.com"      score one URL and print it

The output has the same rows and columns plus
    score   0 to 1, higher = more suspicious
    alert   1 if score >= the threshold chosen on validation, else 0

URLs   -> character-level CNN (Part 1.3), models/cnn.pt
events -> GRU (Part 2.3), models/rnn.pt, through hdfs_predict.score_logs
URLs are only read as text. Nothing is opened or resolved.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from hdfs_predict import score_logs

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    """Same network as in part1_phishing.ipynb."""

    def __init__(self, vocab_size, emb_dim=32, n_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, n_filters, kernel_size)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters, 1)

    def forward(self, x):
        h = self.emb(x).transpose(1, 2)
        h = torch.relu(self.conv(h)).max(dim=2).values
        return self.out(self.drop(h)).squeeze(1)


def load_cnn(models=MODELS):
    """Return the trained CNN, its character vocabulary, the length L and the threshold."""
    checkpoint = torch.load(models / "cnn.pt", map_location="cpu", weights_only=True)
    model = CharCNN(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()                                     # switches dropout off
    vocab = json.loads((models / "cnn_vocab.json").read_text(encoding="utf-8"))["char2idx"]
    config = json.loads((models / "cnn_threshold.json").read_text(encoding="utf-8"))
    return model, vocab, config["L"], config["threshold"]


def encode(url, vocab, L):
    """First L characters as numbers: 0 = padding, 1 = character not seen in training."""
    ids = [vocab.get(ch, 1) for ch in url[:L]]
    return ids + [0] * (L - len(ids))


def score_urls(frame, models=MODELS):
    """Return a copy of the table with score and alert for the column url."""
    out = frame.copy()
    if out["url"].isna().any():
        raise ValueError("The column url has empty rows.")
    model, vocab, L, threshold = load_cnn(models)
    urls = out["url"].astype(str).str.strip()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(urls), 2048):
            batch = [encode(u, vocab, L) for u in urls.iloc[start:start + 2048]]
            scores.extend(torch.sigmoid(model(torch.tensor(batch))).tolist())
    out["score"] = scores
    out["alert"] = (out["score"] >= threshold).astype(int)
    return out


def predict(frame):
    """Choose the model by the column name."""
    frame = frame.rename(columns={c: c.strip().lower() for c in frame.columns
                                  if c.strip().lower() in ("url", "events")})
    has_url, has_events = "url" in frame.columns, "events" in frame.columns
    if has_url == has_events:
        raise ValueError("The CSV needs exactly one of the columns: url, events.")
    if frame.empty:
        raise ValueError("The CSV has no rows.")
    return score_urls(frame) if has_url else score_logs(frame)


def main():
    parser = argparse.ArgumentParser(description="Score URLs or HDFS log blocks.")
    parser.add_argument("input_csv", nargs="?")
    parser.add_argument("output_csv", nargs="?")
    parser.add_argument("--url", action="append", help="score one URL (can be repeated)")
    args = parser.parse_args()

    if args.url:
        result = predict(pd.DataFrame({"url": args.url}))
        for row in result.itertuples():
            print(f"{row.score:.4f}  alert={row.alert}  {row.url}")
        return
    if not (args.input_csv and args.output_csv):
        parser.error("give input.csv and output.csv, or --url")
    result = predict(pd.read_csv(args.input_csv))
    result.to_csv(args.output_csv, index=False)
    print(f"{len(result)} rows scored, {int(result['alert'].sum())} alerts -> {args.output_csv}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")
