"""
Mutual information estimation between input tokens and layer representations.

Methods:
1. Linear probing: cross-entropy of a linear probe is an upper bound on H(X|H_l),
   so I(X; H_l) >= H(X) - CE_probe. Higher probe accuracy = more MI preserved.
2. Subspace alignment: measures overlap between content and position embedding subspaces.
3. Representation entropy: spectral entropy of hidden state covariance at each layer.
"""

import os
import json
import argparse

import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from scipy.linalg import svdvals, subspace_angles
from tqdm import tqdm
from transformers import GPT2TokenizerFast
from datasets import load_dataset

from config import ModelConfig, TrainConfig, PE_TYPES
from model import TransformerLM


def load_model(pe_type: str, checkpoint_dir: str, device: str) -> TransformerLM:
    ckpt_path = os.path.join(checkpoint_dir, f"best_{pe_type}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ModelConfig(**ckpt["model_config"])
    model = TransformerLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def extract_hidden_states(
    model: TransformerLM, tokens: torch.Tensor, device: str,
    max_samples: int = 2000, seq_len: int = 512,
):
    """Extract hidden states at each layer for a subset of tokens."""
    n_seqs = min(max_samples // seq_len, (len(tokens) - 1) // seq_len)
    all_hidden = None
    all_targets = []

    with torch.no_grad():
        for i in tqdm(range(n_seqs), desc="Extracting hidden states"):
            start = i * seq_len
            x = tokens[start : start + seq_len].unsqueeze(0).to(device)
            _, _, hidden_states = model(x, return_hidden=True)

            if all_hidden is None:
                all_hidden = [[] for _ in range(len(hidden_states))]
            for l, h in enumerate(hidden_states):
                all_hidden[l].append(h.squeeze(0).cpu().numpy())
            all_targets.append(x.squeeze(0).cpu().numpy())

    hidden_arrays = [np.concatenate(h, axis=0) for h in all_hidden]
    target_array = np.concatenate(all_targets, axis=0)
    return hidden_arrays, target_array


def linear_probe_mi(
    hidden_states: list[np.ndarray],
    targets: np.ndarray,
    n_train: int = 8000,
    n_classes: int = 1000,
):
    """
    Estimate MI via linear probing at each layer.
    Uses top-k most frequent tokens for tractability.
    Returns probe accuracy and cross-entropy at each layer.
    """
    unique, counts = np.unique(targets.flatten(), return_counts=True)
    top_k_idx = np.argsort(-counts)[:n_classes]
    top_k_tokens = set(unique[top_k_idx])

    mask = np.array([t in top_k_tokens for t in targets.flatten()])
    flat_targets = targets.flatten()[mask]

    token_to_label = {t: i for i, t in enumerate(sorted(top_k_tokens))}
    labels = np.array([token_to_label[t] for t in flat_targets])

    if len(labels) > n_train * 2:
        indices = np.random.choice(len(labels), n_train * 2, replace=False)
    else:
        indices = np.arange(len(labels))

    split = len(indices) // 2
    train_idx, test_idx = indices[:split], indices[split:]

    results = []
    for l, h in enumerate(tqdm(hidden_states, desc="Linear probing")):
        flat_h = h.reshape(-1, h.shape[-1])[mask]

        pca = PCA(n_components=min(128, h.shape[-1]))
        flat_h_pca = pca.fit_transform(flat_h)

        X_train, y_train = flat_h_pca[train_idx], labels[train_idx]
        X_test, y_test = flat_h_pca[test_idx], labels[test_idx]

        clf = LogisticRegression(
            max_iter=1000, solver="saga", C=1.0, n_jobs=-1
        )
        clf.fit(X_train, y_train)
        accuracy = clf.score(X_test, y_test)

        probs = clf.predict_proba(X_test)
        # Align test labels with the classifier's seen classes. It's possible
        # some token labels appear only in the held-out test set and were
        # never observed during training; `predict_proba` then doesn't
        # include probabilities for those classes. Handle such cases by
        # assigning a tiny probability (high loss) for unseen classes.
        class_pos = {c: i for i, c in enumerate(clf.classes_)}
        ce_vals = []
        for i, y in enumerate(y_test):
            pos = class_pos.get(y)
            if pos is None:
                # Unseen class in training set -> very low probability
                ce_vals.append(-np.log(1e-10))
            else:
                ce_vals.append(-np.log(probs[i, pos] + 1e-10))
        ce = float(np.mean(ce_vals))

        results.append({"layer": l, "accuracy": accuracy, "cross_entropy": ce})
        print(f"  Layer {l}: acc={accuracy:.4f}, CE={ce:.4f}")

    return results


def subspace_alignment(model: TransformerLM, n_components: int = 64):
    """
    Measure alignment between token embedding and positional encoding subspaces.
    Returns alignment score alpha and principal angles.
    """
    E = model.get_embedding_matrix().cpu().numpy()
    P = model.get_position_matrix()
    if P is None:
        return {
            "alpha": 0.0,
            "principal_angles_deg": [],
            "mean_principal_angle_deg": 0.0,
            "pe_spectral_entropy": 0.0,
            "pe_singular_values": [],
            "embedding_effective_rank": 0.0,
        }
    P = P.cpu().numpy()

    pca_e = PCA(n_components=min(n_components, E.shape[0], E.shape[1]))
    pca_p = PCA(n_components=min(n_components, P.shape[0], P.shape[1]))
    E_reduced = pca_e.fit_transform(E)
    P_reduced = pca_p.fit_transform(P)

    U_E = pca_e.components_.T
    U_P = pca_p.components_.T

    n = min(U_E.shape[1], U_P.shape[1])
    angles = subspace_angles(U_E[:, :n], U_P[:, :n])

    # Compute Frobenius norm of cross-correlation between token embeddings
    # and positional encodings. E has shape (vocab_size, d), P has shape
    # (seq_len, d) so use E @ P.T which yields (vocab_size, seq_len).
    alpha = np.linalg.norm(E @ P.T, "fro") / (
        np.linalg.norm(E, "fro") * np.linalg.norm(P, "fro") + 1e-10
    )

    sv_p = svdvals(P)
    sv_p = sv_p / (sv_p.sum() + 1e-10)
    spectral_entropy = -np.sum(sv_p * np.log(sv_p + 1e-10))

    sv_e = svdvals(E)
    sv_e = sv_e / (sv_e.sum() + 1e-10)
    effective_rank_e = np.exp(-np.sum(sv_e * np.log(sv_e + 1e-10)))

    return {
        "alpha": float(alpha),
        "principal_angles_deg": [float(np.degrees(a)) for a in angles],
        "mean_principal_angle_deg": float(np.degrees(np.mean(angles))),
        "pe_spectral_entropy": float(spectral_entropy),
        "pe_singular_values": sv_p.tolist(),
        "embedding_effective_rank": float(effective_rank_e),
    }


def representation_entropy(hidden_states: list[np.ndarray]):
    """Spectral entropy of hidden state covariance at each layer."""
    results = []
    for l, h in enumerate(hidden_states):
        flat = h.reshape(-1, h.shape[-1])
        sample = flat[np.random.choice(len(flat), min(5000, len(flat)), replace=False)]
        cov = np.cov(sample, rowvar=False)
        sv = svdvals(cov)
        sv = sv / (sv.sum() + 1e-10)
        entropy = -np.sum(sv * np.log(sv + 1e-10))
        effective_rank = np.exp(entropy)
        results.append({
            "layer": l,
            "spectral_entropy": float(entropy),
            "effective_rank": float(effective_rank),
        })
    return results


def run_analysis(
    pe_type: str,
    device: str,
    checkpoint_dir: str,
    results_dir: str,
    max_samples: int = 2000,
    seq_len: int = 512,
):
    print(f"\n{'='*60}")
    print(f"Analyzing model: {pe_type}")
    print(f"{'='*60}")

    model = load_model(pe_type, checkpoint_dir, device)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    hidden_states, targets = extract_hidden_states(
        model, tokens, device, max_samples=max_samples, seq_len=seq_len
    )

    print("\n--- Linear Probing ---")
    probe_results = linear_probe_mi(hidden_states, targets)

    print("\n--- Subspace Alignment ---")
    alignment = subspace_alignment(model)
    print(f"  alpha = {alignment['alpha']:.4f}")
    if alignment["principal_angles_deg"]:
        print(f"  mean principal angle = {alignment['mean_principal_angle_deg']:.1f} deg")

    print("\n--- Representation Entropy ---")
    entropy_results = representation_entropy(hidden_states)
    for r in entropy_results:
        print(f"  Layer {r['layer']}: spectral_entropy={r['spectral_entropy']:.4f}, "
              f"effective_rank={r['effective_rank']:.1f}")

    results = {
        "pe_type": pe_type,
        "probe_results": probe_results,
        "subspace_alignment": alignment,
        "representation_entropy": entropy_results,
    }

    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"mi_{pe_type}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pe_type", type=str, choices=PE_TYPES + ["all"], default="all"
    )
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--max_samples", type=int, default=2000,
                        help="Maximum number of tokens to sample for hidden states")
    parser.add_argument("--seq_len", type=int, default=512,
                        help="Sequence length to use when extracting hidden states")
    args = parser.parse_args()

    pe_types = PE_TYPES if args.pe_type == "all" else [args.pe_type]
    for pe in pe_types:
        run_analysis(
            pe,
            args.device,
            args.checkpoint_dir,
            args.results_dir,
            max_samples=args.max_samples,
            seq_len=args.seq_len,
        )


if __name__ == "__main__":
    main()
