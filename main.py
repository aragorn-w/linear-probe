# %% [markdown]
# # Linear Classifier Probes (Alain & Bengio, 2016)
#
# From-scratch implementation of linear probes for interpreting
# transformer language models. A linear probe is a simple linear
# classifier trained on **frozen** intermediate representations to
# measure what information each layer has learned to encode.
#
# This script:
# 1. Extracts hidden states from every layer of GPT-2 using TransformerLens
# 2. Trains an independent logistic regression probe at each layer
# 3. Evaluates probe accuracy to show how classification-relevant
#    features emerge across depth
# 4. Visualizes the results as a layer-vs-accuracy plot
#
# Task: binary sentiment classification (positive vs. negative words)
# embedded in a carrier sentence, probing whether each layer linearly
# encodes sentiment information in its residual stream.

# %%
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer
from dataclasses import dataclass

# %%
# ──────────────────────────────────────────────────────────────
# Dataset: sentiment-bearing words in carrier sentences
# ──────────────────────────────────────────────────────────────

POSITIVE_WORDS = [
    "wonderful", "excellent", "fantastic", "brilliant", "amazing",
    "delightful", "superb", "outstanding", "magnificent", "glorious",
    "joyful", "beautiful", "charming", "splendid", "terrific",
    "marvelous", "pleasant", "great", "lovely", "perfect",
    "happy", "cheerful", "graceful", "elegant", "triumphant",
    "blissful", "radiant", "vibrant", "spectacular", "exceptional",
    "admirable", "incredible", "impressive", "favorable", "exciting",
    "thrilling", "refreshing", "rewarding", "satisfying", "uplifting",
]

NEGATIVE_WORDS = [
    "terrible", "horrible", "awful", "dreadful", "disgusting",
    "miserable", "pathetic", "atrocious", "abysmal", "appalling",
    "painful", "hideous", "ghastly", "wretched", "horrendous",
    "revolting", "repulsive", "grim", "tragic", "dire",
    "angry", "hostile", "violent", "cruel", "devastating",
    "hopeless", "fearful", "gloomy", "bitter", "agonizing",
    "deplorable", "horrific", "inferior", "offensive", "alarming",
    "disturbing", "distressing", "damaging", "harmful", "destructive",
]

CARRIER_TEMPLATES = [
    "The movie was absolutely {}.",
    "I thought the experience was {}.",
    "The result was clearly {}.",
    "Everyone agreed it was {}.",
    "The overall quality was {}.",
]


def build_dataset(
    positive: list[str],
    negative: list[str],
    templates: list[str],
) -> tuple[list[str], list[int], list[str]]:
    """Build a sentiment dataset by inserting words into carrier sentences.

    Each positive/negative word is placed into every carrier template,
    producing len(words) * len(templates) examples per class.

    Returns:
        sentences: list of full sentences
        labels: 1 for positive, 0 for negative
        target_words: the sentiment word in each sentence
    """
    sentences, labels, target_words = [], [], []

    for word in positive:
        for template in templates:
            sentences.append(template.format(word))
            labels.append(1)
            target_words.append(word)

    for word in negative:
        for template in templates:
            sentences.append(template.format(word))
            labels.append(0)
            target_words.append(word)

    return sentences, labels, target_words


# %%
# ──────────────────────────────────────────────────────────────
# Linear probe: from-scratch logistic regression
# ──────────────────────────────────────────────────────────────

@dataclass
class ProbeResult:
    """Stores training results for a single layer's probe."""
    layer: int
    train_acc: float
    test_acc: float
    train_losses: list[float]


class LinearProbe(nn.Module):
    """Single-layer logistic regression classifier.

    Maps a d_model-dimensional representation to a binary prediction
    via a learned linear transformation + sigmoid:

        P(positive | h) = sigmoid(w^T h + b)

    This is the simplest possible classifier — if it achieves high
    accuracy, the representation must linearly encode the target feature.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def train_probe(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    d_model: int,
    lr: float = 1e-2,
    epochs: int = 200,
    device: torch.device = torch.device("cpu"),
) -> tuple[LinearProbe, ProbeResult]:
    """Train a linear probe via gradient descent on binary cross-entropy.

    Args:
        X_train: training representations, shape (n_train, d_model)
        y_train: training labels, shape (n_train,)
        X_test: test representations, shape (n_test, d_model)
        y_test: test labels, shape (n_test,)
        d_model: dimensionality of the representations
        lr: learning rate for Adam optimizer
        epochs: number of training epochs

    Returns:
        (probe, result) — the trained probe and its evaluation metrics.
    """
    probe = LinearProbe(d_model).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    losses = []
    for epoch in range(epochs):
        probe.train()
        logits = probe(X_train)
        loss = criterion(logits, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    probe.eval()
    with torch.no_grad():
        train_preds = (probe(X_train) > 0).float()
        test_preds = (probe(X_test) > 0).float()
        train_acc = (train_preds == y_train).float().mean().item()
        test_acc = (test_preds == y_test).float().mean().item()

    return probe, ProbeResult(
        layer=-1,  # filled in by caller
        train_acc=train_acc,
        test_acc=test_acc,
        train_losses=losses,
    )


# %%
# ──────────────────────────────────────────────────────────────
# Representation extraction
# ──────────────────────────────────────────────────────────────

def extract_target_representations(
    model: HookedTransformer,
    sentences: list[str],
    target_words: list[str],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Extract the residual stream vector at the target word's position for every layer.

    For each sentence, the target word (the sentiment adjective) is located
    by tokenizing the sentence and finding which token position corresponds
    to the target word. The residual stream activation at that position is
    extracted from every layer.

    Args:
        model: a HookedTransformer (TransformerLens) model
        sentences: list of carrier sentences
        target_words: the sentiment word in each sentence
        device: torch device

    Returns:
        Dictionary mapping layer index (0 = embedding, 1..n_layers = after
        each transformer block) to a tensor of shape (n_sentences, d_model).
    """
    n_layers = model.cfg.n_layers
    # layer 0 = post-embedding, layers 1..n_layers = post-block
    representations: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers + 1)}

    for sentence, word in zip(sentences, target_words):
        tokens = model.to_tokens(sentence, prepend_bos=True)
        str_tokens = model.to_str_tokens(sentence, prepend_bos=True)

        # Find position of the target word token
        target_pos = None
        for pos, tok in enumerate(str_tokens):
            if word.lower() in tok.strip().lower():
                target_pos = pos
                break

        if target_pos is None:
            # Fallback: use the second-to-last token (usually the adjective)
            target_pos = len(str_tokens) - 2

        with torch.no_grad():
            _, cache = model.run_with_cache(tokens.to(device))

        # Layer 0: post-embedding (hook_embed + hook_pos_embed = resid_pre of block 0)
        h0 = cache["blocks.0.hook_resid_pre"][0, target_pos]
        representations[0].append(h0.cpu())

        # Layers 1..n_layers: post-block residual stream
        for layer in range(n_layers):
            h = cache[f"blocks.{layer}.hook_resid_post"][0, target_pos]
            representations[layer + 1].append(h.cpu())

    return {layer: torch.stack(vecs) for layer, vecs in representations.items()}


# %%
# ──────────────────────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────────────────────

def plot_probe_accuracy(results: list[ProbeResult], save_path: str = "probe_accuracy.png"):
    """Plot test accuracy of linear probes across layers.

    The x-axis is the layer index (0 = embedding, 1..N = transformer blocks).
    A monotonically increasing curve confirms the Alain & Bengio (2016) finding
    that linear separability increases with depth.
    """
    layers = [r.layer for r in results]
    test_accs = [r.test_acc for r in results]
    train_accs = [r.train_acc for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy across layers
    ax1.plot(layers, test_accs, "o-", color="#2196F3", linewidth=2, label="Test accuracy")
    ax1.plot(layers, train_accs, "s--", color="#FF9800", linewidth=1.5, alpha=0.7, label="Train accuracy")
    ax1.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Chance level")
    ax1.set_xlabel("Layer", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("Linear Probe Accuracy by Layer", fontsize=14)
    ax1.set_ylim(0.4, 1.05)
    ax1.set_xticks(layers)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Training loss curves for selected layers
    selected = [results[0], results[len(results) // 2], results[-1]]
    for r in selected:
        label = f"Layer {r.layer}"
        if r.layer == 0:
            label = "Embed"
        ax2.plot(r.train_losses, label=label, alpha=0.8)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("BCE Loss", fontsize=12)
    ax2.set_title("Training Loss (Selected Layers)", fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


# %%
# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Build dataset ---
    sentences, labels, target_words = build_dataset(
        POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
    )
    print(f"Dataset: {len(sentences)} sentences ({sum(labels)} positive, {len(labels) - sum(labels)} negative)")

    # --- Load model ---
    print("Loading GPT-2...")
    model = HookedTransformer.from_pretrained("gpt2", device=device)
    model.eval()
    print(f"Model: {model.cfg.model_name}, {model.cfg.n_layers} layers, d_model={model.cfg.d_model}")

    # --- Extract representations ---
    print("Extracting representations at every layer...")
    layer_reps = extract_target_representations(model, sentences, target_words, device)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)

    # --- Train/test split (stratified by word, not by sentence) ---
    # Split by unique words so the probe must generalize to unseen words,
    # not just memorize word-template combinations.
    n_pos = len(POSITIVE_WORDS)
    n_neg = len(NEGATIVE_WORDS)
    n_templates = len(CARRIER_TEMPLATES)

    split_pos = int(0.75 * n_pos)  # 30 train, 10 test
    split_neg = int(0.75 * n_neg)

    train_indices, test_indices = [], []
    for i in range(n_pos):
        idxs = list(range(i * n_templates, (i + 1) * n_templates))
        if i < split_pos:
            train_indices.extend(idxs)
        else:
            test_indices.extend(idxs)
    offset = n_pos * n_templates
    for i in range(n_neg):
        idxs = list(range(offset + i * n_templates, offset + (i + 1) * n_templates))
        if i < split_neg:
            train_indices.extend(idxs)
        else:
            test_indices.extend(idxs)

    y_train = labels_tensor[train_indices]
    y_test = labels_tensor[test_indices]
    print(f"Split: {len(train_indices)} train, {len(test_indices)} test (by word, not sentence)")

    # --- Train a probe at each layer ---
    results: list[ProbeResult] = []
    n_layers = model.cfg.n_layers

    for layer in range(n_layers + 1):
        X = layer_reps[layer]
        X_train = X[train_indices]
        X_test = X[test_indices]

        _, result = train_probe(X_train, y_train, X_test, y_test, model.cfg.d_model, device=device)
        result.layer = layer

        layer_name = "Embed" if layer == 0 else f"Layer {layer:>2}"
        print(f"  {layer_name}:  train_acc={result.train_acc:.3f}  test_acc={result.test_acc:.3f}")
        results.append(result)

    # --- Visualize ---
    plot_probe_accuracy(results)

    print(f"\nBest layer: {max(results, key=lambda r: r.test_acc).layer} "
          f"(test_acc={max(r.test_acc for r in results):.3f})")
