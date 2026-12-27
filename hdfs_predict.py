"""HDFS branch for the team's predict.py. No training or input network access."""
from pathlib import Path
import json
import re
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class BlockGRU(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size,16,padding_idx=0)
        self.gru = nn.GRU(16,64,batch_first=True)
        self.head = nn.Linear(64,1)

    def forward(self,x,lengths):
        packed = pack_padded_sequence(self.emb(x),lengths,
                                      batch_first=True,enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(-1)


def score_logs(frame, models=Path(__file__).resolve().parent/'models'):
    """Return a copy of a DataFrame with score and alert added."""
    models = Path(models)
    vocab = json.loads((models/'rnn_vocab.json').read_text())
    config = json.loads((models/'rnn_threshold.json').read_text())
    model = BlockGRU(len(vocab))
    model.load_state_dict(torch.load(models/'rnn.pt',map_location='cpu',weights_only=True))
    model.eval()
    out = frame.copy()
    scores = []
    for start in range(0,len(out),256):
        seqs = []
        for row,value in enumerate(out.events.iloc[start:start+256],start+2):
            s = str(value).strip()
            if not re.fullmatch(r"\[?\s*E\d+(?:(?:\s*,\s*|\s+)E\d+)*\s*\]?",s) or s.startswith('[')!=s.endswith(']'):
                raise ValueError(f'Invalid events in CSV row {row}. Expected E5 E22 E9')
            tokens = re.findall(r'E\d+',s)[:config['L']]
            seqs.append(torch.tensor([vocab.get(e,1) for e in tokens]))
        lengths = torch.tensor([len(x) for x in seqs])
        x = nn.utils.rnn.pad_sequence(seqs,batch_first=True)
        with torch.inference_mode():
            scores.extend(model(x,lengths).sigmoid().tolist())
    out['score'] = scores
    out['alert'] = (out.score>=config['threshold']).astype(int)
    return out


if __name__ == '__main__':
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv')
    parser.add_argument('output_csv')
    args = parser.parse_args()
    score_logs(pd.read_csv(args.input_csv)).to_csv(args.output_csv,index=False)
