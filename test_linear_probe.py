"""Tests for linear probe implementation.

Unit tests cover dataset construction, probe architecture, and training logic.
Integration tests load GPT-2 and verify end-to-end representation extraction
and probe training.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

from main import (
    POSITIVE_WORDS,
    NEGATIVE_WORDS,
    CARRIER_TEMPLATES,
    build_dataset,
    LinearProbe,
    ProbeResult,
    train_probe,
    plot_probe_accuracy,
    extract_target_representations,
)


# ──────────────────────────────────────────────────────────────
# Dataset tests
# ──────────────────────────────────────────────────────────────

class TestBuildDataset:
    def test_correct_total_count(self):
        sentences, labels, words = build_dataset(
            POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
        )
        expected = (len(POSITIVE_WORDS) + len(NEGATIVE_WORDS)) * len(CARRIER_TEMPLATES)
        assert len(sentences) == expected
        assert len(labels) == expected
        assert len(words) == expected

    def test_balanced_classes(self):
        sentences, labels, words = build_dataset(
            POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
        )
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        assert n_pos == n_neg

    def test_labels_are_binary(self):
        _, labels, _ = build_dataset(
            POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
        )
        assert all(l in (0, 1) for l in labels)

    def test_positive_labels_first(self):
        _, labels, _ = build_dataset(
            POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
        )
        n_pos_expected = len(POSITIVE_WORDS) * len(CARRIER_TEMPLATES)
        assert all(l == 1 for l in labels[:n_pos_expected])
        assert all(l == 0 for l in labels[n_pos_expected:])

    def test_target_words_in_sentences(self):
        sentences, _, words = build_dataset(
            POSITIVE_WORDS, NEGATIVE_WORDS, CARRIER_TEMPLATES,
        )
        for sentence, word in zip(sentences, words):
            assert word in sentence

    def test_each_word_appears_in_all_templates(self):
        sentences, _, words = build_dataset(
            ["good"], ["bad"], CARRIER_TEMPLATES,
        )
        assert len(sentences) == 2 * len(CARRIER_TEMPLATES)

    def test_empty_inputs(self):
        sentences, labels, words = build_dataset([], [], CARRIER_TEMPLATES)
        assert len(sentences) == 0
        assert len(labels) == 0

    def test_single_template(self):
        sentences, labels, words = build_dataset(
            ["good", "great"], ["bad"], ["It was {}."],
        )
        assert len(sentences) == 3
        assert sum(labels) == 2  # 2 positive


# ──────────────────────────────────────────────────────────────
# LinearProbe architecture tests
# ──────────────────────────────────────────────────────────────

class TestLinearProbe:
    def test_output_shape_single(self):
        probe = LinearProbe(d_model=64)
        x = torch.randn(1, 64)
        out = probe(x)
        assert out.shape == (1,)

    def test_output_shape_batch(self):
        probe = LinearProbe(d_model=128)
        x = torch.randn(32, 128)
        out = probe(x)
        assert out.shape == (32,)

    def test_is_nn_module(self):
        probe = LinearProbe(d_model=64)
        assert isinstance(probe, nn.Module)

    def test_has_trainable_params(self):
        probe = LinearProbe(d_model=64)
        params = list(probe.parameters())
        assert len(params) == 2  # weight and bias
        assert all(p.requires_grad for p in params)

    def test_param_count(self):
        d = 768
        probe = LinearProbe(d_model=d)
        total = sum(p.numel() for p in probe.parameters())
        assert total == d + 1  # weight (d) + bias (1)

    def test_output_is_real_valued(self):
        probe = LinearProbe(d_model=64)
        x = torch.randn(10, 64)
        out = probe(x)
        assert out.dtype == torch.float32
        assert not torch.isnan(out).any()


# ──────────────────────────────────────────────────────────────
# Training tests (synthetic data)
# ──────────────────────────────────────────────────────────────

class TestTrainProbe:
    @pytest.fixture
    def linearly_separable_data(self):
        """Generate data that is perfectly linearly separable."""
        torch.manual_seed(42)
        d = 32
        n = 200
        # Class 0: mean at -2, class 1: mean at +2 (in first dimension)
        X_pos = torch.randn(n // 2, d) + torch.tensor([2.0] + [0.0] * (d - 1))
        X_neg = torch.randn(n // 2, d) + torch.tensor([-2.0] + [0.0] * (d - 1))
        X = torch.cat([X_pos, X_neg])
        y = torch.cat([torch.ones(n // 2), torch.zeros(n // 2)])

        # Shuffle
        perm = torch.randperm(n)
        X, y = X[perm], y[perm]

        split = int(0.75 * n)
        return X[:split], y[:split], X[split:], y[split:], d

    def test_returns_probe_and_result(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        probe, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=50)
        assert isinstance(probe, LinearProbe)
        assert isinstance(result, ProbeResult)

    def test_high_accuracy_on_separable_data(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        _, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=100)
        assert result.train_acc > 0.85
        assert result.test_acc > 0.75

    def test_loss_decreases(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        _, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=100)
        assert result.train_losses[-1] < result.train_losses[0]

    def test_losses_are_finite(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        _, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=50)
        assert all(np.isfinite(l) for l in result.train_losses)

    def test_correct_number_of_losses(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        _, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=73)
        assert len(result.train_losses) == 73

    def test_accuracy_bounds(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        _, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=10)
        assert 0.0 <= result.train_acc <= 1.0
        assert 0.0 <= result.test_acc <= 1.0

    def test_random_data_near_chance(self):
        """On random labels, a probe should not achieve high accuracy."""
        torch.manual_seed(99)
        d = 32
        n = 200
        X = torch.randn(n, d)
        y = torch.randint(0, 2, (n,)).float()
        split = 150
        _, result = train_probe(X[:split], y[:split], X[split:], y[split:], d, epochs=50)
        assert result.test_acc < 0.75  # should be near chance (~0.5)

    def test_gpu_if_available(self, linearly_separable_data):
        X_train, y_train, X_test, y_test, d = linearly_separable_data
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        probe, result = train_probe(X_train, y_train, X_test, y_test, d, epochs=10, device=device)
        # Probe params should be on the correct device
        assert next(probe.parameters()).device.type == device.type


# ──────────────────────────────────────────────────────────────
# ProbeResult tests
# ──────────────────────────────────────────────────────────────

class TestProbeResult:
    def test_fields(self):
        r = ProbeResult(layer=5, train_acc=0.9, test_acc=0.85, train_losses=[0.5, 0.3])
        assert r.layer == 5
        assert r.train_acc == 0.9
        assert r.test_acc == 0.85
        assert r.train_losses == [0.5, 0.3]


# ──────────────────────────────────────────────────────────────
# Visualization tests
# ──────────────────────────────────────────────────────────────

class TestPlotProbeAccuracy:
    def test_saves_file(self, tmp_path):
        results = [
            ProbeResult(layer=i, train_acc=0.5 + i * 0.04, test_acc=0.5 + i * 0.03,
                        train_losses=[0.7 - j * 0.01 for j in range(50)])
            for i in range(5)
        ]
        path = str(tmp_path / "test_plot.png")
        plot_probe_accuracy(results, save_path=path)
        assert (tmp_path / "test_plot.png").exists()
        assert (tmp_path / "test_plot.png").stat().st_size > 0


# ──────────────────────────────────────────────────────────────
# Integration tests (require GPT-2 download)
# ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def gpt2_model():
    """Load GPT-2 once for all integration tests."""
    from transformer_lens import HookedTransformer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HookedTransformer.from_pretrained("gpt2", device=device)
    model.eval()
    return model, device


class TestExtractRepresentations:
    def test_returns_all_layers(self, gpt2_model):
        model, device = gpt2_model
        sentences = ["The movie was absolutely wonderful."]
        words = ["wonderful"]
        reps = extract_target_representations(model, sentences, words, device)
        assert len(reps) == model.cfg.n_layers + 1  # embed + n_layers

    def test_correct_shape(self, gpt2_model):
        model, device = gpt2_model
        sentences = ["The movie was great.", "I thought it was terrible."]
        words = ["great", "terrible"]
        reps = extract_target_representations(model, sentences, words, device)
        for layer, tensor in reps.items():
            assert tensor.shape == (2, model.cfg.d_model)

    def test_representations_differ_across_layers(self, gpt2_model):
        model, device = gpt2_model
        sentences = ["The movie was absolutely wonderful."]
        words = ["wonderful"]
        reps = extract_target_representations(model, sentences, words, device)
        # Embedding and final layer should produce different vectors
        assert not torch.allclose(reps[0], reps[model.cfg.n_layers], atol=1e-3)

    def test_representations_are_finite(self, gpt2_model):
        model, device = gpt2_model
        sentences = ["It was great.", "It was awful."]
        words = ["great", "awful"]
        reps = extract_target_representations(model, sentences, words, device)
        for tensor in reps.values():
            assert torch.isfinite(tensor).all()


class TestEndToEnd:
    def test_probe_on_real_representations(self, gpt2_model):
        """Train a probe on a small subset and verify it runs without error."""
        model, device = gpt2_model
        pos = ["wonderful", "excellent", "fantastic", "brilliant", "amazing"]
        neg = ["terrible", "horrible", "awful", "dreadful", "disgusting"]
        templates = ["The movie was absolutely {}."]

        sentences, labels, words = build_dataset(pos, neg, templates)
        reps = extract_target_representations(model, sentences, words, device)
        y = torch.tensor(labels, dtype=torch.float32)

        # Train on all data (small set, just checking it runs)
        X = reps[model.cfg.n_layers]  # last layer
        probe, result = train_probe(X, y, X, y, model.cfg.d_model, epochs=100, device=device)

        assert result.train_acc > 0.5  # should do better than chance on last layer
        assert len(result.train_losses) == 100
