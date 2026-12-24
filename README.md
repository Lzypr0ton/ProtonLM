# ProtonLM

ProtonLM is a small language-model training project built from video transcripts. Training is intended to run in Google Colab; PyTorch does not need to be installed on your local Windows machine.

## Project layout

```text
ProtonLM/
├── all_transcript.txt          # Local-only merged transcript text
├── ids.txt                     # 32 source video IDs
├── Video_Transcripts/          # Local-only raw .vtt files (currently 28/32)
├── data/
│   ├── train.txt               # Local-only: 90% of unique transcript lines
│   ├── val.txt                 # Local-only: remaining 10%
│   ├── evals.jsonl             # 12 prompt/expected pairs
│   └── stats.json              # Dataset line and byte counts
├── scripts/
│   └── split_data.py           # Rebuilds train.txt, val.txt, and stats.json
├── notebooks/
│   └── train_proton.ipynb      # Nine-cell Colab training workflow
├── models/                     # Created by the notebook; generated files are ignored by Git
└── visual_guide/                # Project reference images and generated loss plot
```

Four IDs in `ids.txt` do not yet have a matching transcript file: `FgJTqmpS2Jo`, `19ERkOgaJfE`, `SG07wNHyeOw`, and `6pp7L-jcLIc`. The current transcript folder contains 28 files; the split data and merged transcript reflect the files currently available.

The available transcripts are about Figma/design, not proton physics. Cleaning and tokenization fix subtitle artifacts and word spacing, but the model needs proton/quark source text in its training data to answer proton questions.

For better Figma completions, add more rights-cleared Figma transcripts to `all_transcript.txt` before splitting the data. Keep evaluation prompts out of training. The notebook trains for up to 200 epochs, stops after 10 epochs without validation improvement, and restores the checkpoint with the lowest validation loss.

Raw and derived transcript text stays local and is excluded from this public repository. Only publish transcript material if you have the rights to redistribute it.

## Exact commands, in order

### Step 1 — Local (PowerShell, in `C:\Users\Sachin\OneDrive\Desktop\ProtonLM`)

```powershell
# Fix the transcript (strip VTT metadata, merge all files in playlist order)
$ids = Get-Content ids.txt | ForEach-Object { $_.Trim() }
$ids | ForEach-Object {
    $file = "Video_Transcripts\$_.en.vtt"
    if (Test-Path $file) {
        "`n[VIDEO $_]"
        Get-Content $file | Where-Object { $_ -match '\S' } | Where-Object { $_ -notmatch '^\d+$' -and $_ -notmatch 'WEBVTT' -and $_ -notmatch '-->' }
    }
} | Set-Content -Encoding utf8 all_transcript.txt

# Verify it worked
(Get-Content all_transcript.txt -Raw).Length
```

Should print a number greater than 0. If it prints `0`, something is still wrong. Missing transcript files are skipped; currently four of the 32 IDs have no matching `.vtt` file.

### Step 2 — Colab (new notebook, T4 GPU)

**Cell 1** (run first):
```python
import os
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
```

**Cell 2** (upload `all_transcript.txt` into Colab's `data/` folder via the Files pane, then run):
```python
import html, re

raw_lines = open("data/all_transcript.txt", encoding="utf-8-sig").read().splitlines()
lines = []
for line in raw_lines:
    line = html.unescape(re.sub(r"<[^>]+>", "", line)).strip()
    if line and not line.startswith("[VIDEO"):
        lines.append(line)
seen = set(); unique = []
for l in lines:
    if l not in seen:
        seen.add(l); unique.append(l)
split = int(len(unique) * 0.9)
open("data/train.txt", "w", encoding="utf-8").write(" ".join(unique[:split]))
open("data/val.txt", "w", encoding="utf-8").write(" ".join(unique[split:]))
print(f"train: {len(unique[:split])} lines, val: {len(unique[split:])} lines")
```

**Cell 3:**
```python
%pip install -q "tokenizers<1"

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import math

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
```

The version constraint keeps the BPE `trainers` API used below. If the notebook reports that a kernel restart is needed after installation, restart it and rerun Cells 1–3.

**Cell 4:**
```python
tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=2048,
    special_tokens=["[UNK]"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)
tokenizer.train(["data/train.txt"], trainer)
tokenizer.save("models/tokenizer.json")
V = tokenizer.get_vocab_size()
print(f"Vocab size: {V}")
```

**Cell 5:**
```python
class TextDataset(Dataset):
    def __init__(self, path, tokenizer, block_size=256):
        text = open(path, encoding="utf-8").read()
        ids = tokenizer.encode(text).ids
        self.data = torch.tensor(ids)
        self.block_size = block_size
    def __len__(self):
        return (len(self.data) - 1) // self.block_size
    def __getitem__(self, i):
        start = i * self.block_size
        x = self.data[start:start+self.block_size]
        y = self.data[start+1:start+self.block_size+1]
        return x, y

B = 256
train_ds = TextDataset("data/train.txt", tokenizer, B)
val_ds = TextDataset("data/val.txt", tokenizer, B)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=32)
```

**Cell 6:**
```python
class TinyGPT(nn.Module):
    def __init__(self, vocab, n_embd=128, n_head=4, n_layer=4, block_size=256):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(n_embd, n_head, dim_feedforward=n_embd*4, batch_first=True)
            for _ in range(n_layer)
        ])
        self.lm_head = nn.Linear(n_embd, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        self.ln_f = nn.LayerNorm(n_embd)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(block_size, block_size), diagonal=1).bool()
        )
    def forward(self, x, targets=None):
        Bsz, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        mask = self.causal_mask[:T, :T]
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        logits = self.lm_head(self.ln_f(h))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

model = TinyGPT(V).to(device)
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
print(f"Initial loss ≈ ln(V) = {math.log(V):.3f}")
```

If you already ran an earlier version, rerun Cells 2–9 so the data format, tokenizer, model, and checkpoint stay in sync.

**Cell 7:**
```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
EPOCHS = 200
PATIENCE = 10
best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0
checkpoint_path = "models/checkpoint.pt"

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    train_tokens = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        _, loss = model(xb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        token_count = yb.numel()
        train_loss += loss.item() * token_count
        train_tokens += token_count

    model.eval()
    val_loss = 0.0
    val_tokens = 0
    with torch.no_grad():
        for xb, yb in val_dl:
            yb = yb.to(device)
            _, loss = model(xb.to(device), yb)
            token_count = yb.numel()
            val_loss += loss.item() * token_count
            val_tokens += token_count

    avg_train_loss = train_loss / train_tokens
    avg_val_loss = val_loss / val_tokens
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_epoch = epoch + 1
        epochs_without_improvement = 0
        torch.save(model.state_dict(), checkpoint_path)
    else:
        epochs_without_improvement += 1

    print(f"Epoch {epoch+1}: train={avg_train_loss:.4f}  val={avg_val_loss:.4f}")
    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping after {PATIENCE} epochs without validation improvement.")
        break

model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
print(f"Restored best checkpoint: epoch {best_epoch}, val={best_val_loss:.4f}")
```

**Cell 8:**
```python
tokenizer.save("models/tokenizer.json")
print(f"Tokenizer saved. Best checkpoint: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
```

**Cell 9** (test generation):
```python
model.eval()
prompt = "In Figma, a frame is similar to"
prompt_ids = tokenizer.encode(prompt).ids
ids = prompt_ids.copy()
with torch.no_grad():
    for _ in range(20):
        context = torch.tensor([ids[-model.block_size:]], device=device)
        logits, _ = model(context)
        logits = logits[0, -1] / 0.8
        values, indices = torch.topk(logits, k=min(40, logits.numel()))
        probabilities = torch.softmax(values, dim=-1)
        next_id = indices[torch.multinomial(probabilities, num_samples=1)].item()
        ids.append(next_id)
print(tokenizer.decode(ids))
```

Run Step 1 locally, then run Cells 1–9 in order in Colab. PyTorch is supplied by Colab; this workflow does not install PyTorch locally.
