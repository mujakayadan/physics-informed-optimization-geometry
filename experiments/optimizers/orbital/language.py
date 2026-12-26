"""Paired small Transformer transfer experiments on text. See paper/orbital/language.md."""

import argparse
import gc
import hashlib
import io
import json
import math
import re
import time
import urllib.request
import zipfile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from records import HERE, OUT, ROOT, digest, environment, hashes, save
from training import ARMS, OPTIONS, OrbitalAdamW

PROTOCOL = {
    "language": dict(
        url="https://raw.githubusercontent.com/karpathy/char-rnn/"
        "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt",
        sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        size=1115394, offset=1100, context=64, batch=128, epochs=3,
    ),
    "classification": dict(
        url="https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip",
        sha256="afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
        size=84188, offset=1300, context=32, batch=64, epochs=8, split_seed=9103,
    ),
}
Pair = tuple[Tensor, Tensor]


def corpus(task: str) -> bytes:
    spec = PROTOCOL[task]
    path = ROOT / "data-local" / ("shakespeare.txt" if task == "language" else "sentiment.zip")
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(spec["url"], timeout=45) as response:
            data = response.read(spec["size"] + 1)
    if len(data) != spec["size"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected corpus content for {task}")
    if not cached:
        path.parent.mkdir(exist_ok=True)
        pending = path.with_suffix(".part")
        pending.write_bytes(data)
        pending.replace(path)
    return data


def shakespeare(data: bytes) -> tuple[int, list[Pair]]:
    text = data.decode("ascii")
    end, cut = len(text) * 8 // 10, len(text) * 9 // 10
    vocab = {char: i for i, char in enumerate(sorted(set(text[:end])))}
    length = PROTOCOL["language"]["context"]
    splits = []
    for part in (text[:end], text[end:cut], text[cut:]):
        ids = torch.tensor([vocab[c] for c in part])
        # Consecutive blocks share only the preceding prediction as context.
        blocks = ids.unfold(0, length + 1, length)
        splits.append((blocks[:, :-1].contiguous(), blocks[:, 1:].contiguous()))
    return len(vocab), splits


def sentiment(data: bytes) -> tuple[int, list[Pair]]:
    spec = PROTOCOL["classification"]
    unique = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in ("amazon_cells", "imdb", "yelp"):
            path = f"sentiment labelled sentences/{name}_labelled.txt"
            for line in archive.read(path).splitlines():
                text, label = line.decode("utf8").rsplit("\t", 1)
                words = tuple(re.findall(r"[\w']+|[^\w\s]", text.casefold())[:spec["context"]])
                if not words or label not in ("0", "1"):
                    raise ValueError("Empty or invalid sentiment example")
                if unique.setdefault(words, label) != label:
                    raise ValueError("Conflicting labels for identical sentiment inputs")
    rng = torch.Generator().manual_seed(spec["split_seed"])
    order = torch.randperm(len(unique), generator=rng).tolist()
    rows = list(unique.items())
    end, cut = len(rows) * 8 // 10, len(rows) * 9 // 10
    training_words = {w for i in order[:end] for w in rows[i][0]}
    vocab = {word: i for i, word in enumerate(sorted(training_words), start=2)}
    x = torch.zeros(len(rows), spec["context"], dtype=torch.long)
    y = torch.empty(len(rows), dtype=torch.long)
    for i, index in enumerate(order):
        words, label = rows[index]
        x[i, :len(words)] = torch.tensor([vocab.get(w, 1) for w in words])
        y[i] = int(label)
    return len(vocab) + 2, [(x[:end], y[:end]), (x[end:cut], y[end:cut]), (x[cut:], y[cut:])]


class TextTransformer(nn.Module):
    """One pre-normalized self-attention block with a task-specific head."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.causal = cfg["task"] == "language"
        self.heads = cfg["heads"]
        width, vocab = cfg["width"], cfg["vocab"]
        self.embedding = nn.Embedding(vocab, width, padding_idx=None if self.causal else 0)
        self.position = nn.Parameter(0.02 * torch.randn(cfg["context"], width))
        self.query_key_value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab if self.causal else 2)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.embedding(tokens) + self.position
        batch, length, width = x.shape
        qkv = self.query_key_value(x).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        mask = None if self.causal else tokens[:, None, None, :] != 0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=self.causal)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, length, width))
        x = self.norm(x + self.ff(x))
        if not self.causal:
            valid = (tokens != 0).unsqueeze(-1)
            x = (x * valid).sum(1) / valid.sum(1)
        return self.readout(x).reshape(-1, self.readout.out_features)


@torch.inference_mode()
def evaluate(model: nn.Module, data: Pair) -> tuple[float, float]:
    model.eval()
    inputs, labels = data
    totals = torch.zeros(2, device=inputs.device)
    for x, y in zip(inputs.split(256), labels.split(256), strict=True):
        target = y.flatten()
        logits = model(x)
        totals[0] += F.cross_entropy(logits, target, reduction="sum")
        totals[1] += (logits.argmax(-1) == target).sum()
    loss, accuracy = (totals / labels.numel()).tolist()
    return loss, accuracy


def train(cfg: dict, splits: list[Pair]) -> dict:
    (inputs, labels), valid, test = splits
    device = inputs.device
    cuda = device.type == "cuda"
    seed = cfg["offset"] + cfg["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(1000 + seed)
    model = TextTransformer(cfg).to(device)
    options = dict(lr=cfg["lr"], weight_decay=cfg["decay"])
    if cfg["arm"] == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), **options)
    else:
        steps = math.ceil(len(labels) / cfg["batch"]) * cfg["epochs"]
        opt = OrbitalAdamW(model.parameters(), total_steps=steps, **options, **cfg["control"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    history = []
    updates = 0
    diverged = False
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        order = torch.randperm(len(labels), device=device, generator=rng)
        for ids in order.split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                loss = F.cross_entropy(model(inputs[ids]), labels[ids].flatten())
            losses.append(loss.detach())
            loss.backward()
            opt.step()
            updates += 1
        scheduler.step()
        values = torch.stack(losses)
        last = len(labels) - (len(values) - 1) * cfg["batch"]
        mean = (values[:-1].sum() * cfg["batch"] + values[-1] * last) / len(labels)
        train_loss, maximum = torch.stack([mean, values.max()]).tolist()
        val_loss, val_acc = evaluate(model, valid)
        history.append(dict(
            epoch=epoch + 1, seconds=time.perf_counter() - start, train_loss=train_loss,
            max_batch_loss=maximum, val_loss=val_loss, val_acc=val_acc,
        ))
        if maximum > 1e4 or not all(map(math.isfinite, (maximum, train_loss, val_loss))):
            diverged = True
            break
    elapsed = time.perf_counter() - start
    metrics = dict(
        diverged=diverged, grad_evals=updates, total_sec=elapsed,
        sec_per_epoch=elapsed / len(history), samples_per_sec=len(inputs) * len(history) / elapsed,
        state_bytes=sum(t.nbytes for s in opt.state.values() for t in s.values() if torch.is_tensor(t)),
        peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
        parameters=sum(p.numel() for p in model.parameters()),
        train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
        best_acc=max(row["val_acc"] for row in history),
    )
    if not diverged:
        test_loss, test_acc = evaluate(model, test)
        clean_loss, clean_acc = evaluate(model, (inputs, labels))
        metrics.update(
            test_loss=test_loss, test_acc=test_acc, clean_train_acc=clean_acc,
            clean_train_loss=clean_loss, gap=clean_acc - test_acc,
            diverged=not math.isfinite(test_loss) or not math.isfinite(clean_loss),
        )
        if cfg["task"] == "language":
            metrics["bits_per_character"] = test_loss / math.log(2)
    return dict(metrics=metrics, trace=history)


def run(cfg: dict, splits: list[Pair]) -> None:
    path = OUT / "language" / cfg["task"] / f"{cfg['arm']}-{cfg['seed']}.json"
    fingerprint = digest(cfg)
    if path.exists():
        record = json.loads(path.read_text())
        if record["hash"] != fingerprint or digest(record["config"]) != fingerprint:
            raise RuntimeError(f"Run conflict at {path}")
        return
    for attempt in range(2):
        try:
            result = train(cfg, splits)
        except torch.cuda.OutOfMemoryError:
            save(OUT / "failures" / f"{cfg['task']}-{path.stem}-{attempt}.json", cfg)
            if attempt:
                raise
        else:
            save(path, dict(config=cfg, hash=fingerprint, environment=environment(), **result))
            print(path.relative_to(OUT), result["metrics"], flush=True)
            return
        gc.collect()
        torch.cuda.empty_cache()


def experiment(task: str, smoke: bool) -> None:
    preprocess = shakespeare if task == "language" else sentiment
    vocab, splits = preprocess(corpus(task))
    base = PROTOCOL[task] | dict(
        task=task, phase="evaluation", width=64, heads=4, vocab=vocab, lr=0.002, decay=0.01,
        sizes=[len(y) for _, y in splits],
        code=hashes(HERE / "language.py", HERE / "training.py", HERE / "records.py",
                    ROOT / "src/orbital.py"),
    )
    if smoke:
        # Never expose held-out outcomes or write an evaluation record during the CPU check.
        x, y = splits[0]
        splits = [(x[:48], y[:48]), (x[48:64], y[48:64]), (x[64:80], y[64:80])]
        base.update(batch=16, epochs=1)
    else:
        splits = [(x.cuda(), y.cuda()) for x, y in splits]
    for seed in ([0] if smoke else range(20, 25)):
        for arm in ARMS if seed % 2 == 0 else reversed(ARMS):
            cfg = base | dict(seed=seed, arm=arm, control={} if arm == "AdamW" else OPTIONS)
            if smoke:
                metrics = train(cfg, splits)["metrics"]
                if metrics["diverged"] or metrics["grad_evals"] != 3:
                    raise RuntimeError(f"CPU smoke check failed for {task} {arm}")
                print(task, arm, "CPU smoke passed", base["sizes"], vocab, metrics["parameters"])
            else:
                run(cfg, splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="CPU-only train-split check, no records")
    parser.add_argument("--task", choices=tuple(PROTOCOL), help="default runs both tasks")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = True
    for job in ([args.task] if args.task else PROTOCOL):
        experiment(job, args.smoke)
