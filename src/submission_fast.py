%%writefile submission_fast.py
#!/usr/bin/env python3

import argparse
import gc
import logging
import os
import random
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

ONTOLOGIES: Dict[str, str] = {
    "F": "MFO",
    "P": "BPO",
    "C": "CCO",
}

# Configuration
MIN_TERM_FREQUENCY: int = 10
MAX_TERMS_PER_ONTOLOGY: int = 300  
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
N_FEATS = len(AMINO_ACIDS) + 1 

PREDICTION_THRESHOLD: float = 0.01
SAMPLE_FRACTION: float = 1.0    
RANDOM_SEED: int = 42
TEST_BATCH_SIZE: int = 4096

DEFAULT_DATA_DIR: str = os.getenv(
    "CAFA6_DATA_DIR",
    "cafa-6-protein-function-prediction",
)
DEFAULT_OUTPUT_PATH: str = "submission_fast.tsv"


# -----------------------------
# Utils
# -----------------------------

def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_protein_id(header: str) -> str:
    header = header.strip()
    if header.startswith(">"):
        header = header[1:]
    if "|" in header:
        parts = header.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return header.split()[0]


def read_fasta(path: str) -> Iterable[Tuple[str, str]]:
    logging.info("Reading FASTA: %s", path)
    with open(path, "r") as f:
        header = None
        seq_chunks: List[str] = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    pid = parse_protein_id(header)
                    seq = "".join(seq_chunks)
                    yield pid, seq
                header = line
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if header is not None:
            pid = parse_protein_id(header)
            seq = "".join(seq_chunks)
            yield pid, seq


def aa_features(seq: str) -> np.ndarray:
    """Calculate 20 AA frequencies + log1p(length)."""
    vec = np.zeros(N_FEATS, dtype=np.float32)
    L = len(seq)
    if L == 0:
        return vec
    for ch in seq:
        idx = AA_INDEX.get(ch)
        if idx is not None:
            vec[idx] += 1.0
    if L > 0:
        vec[:-1] /= float(L)
    vec[-1] = np.log1p(L)
    return vec


# -----------------------------
# Label handling
# -----------------------------

def load_train_terms(train_terms_path: str) -> pd.DataFrame:
    df = pd.read_csv(train_terms_path, sep="\t")
    expected = {"EntryID", "term", "aspect"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"train_terms.tsv missing cols: {missing}")
    return df


def build_label_index(
    df_terms: pd.DataFrame,
    aspect: str,
    min_freq: int,
    max_terms: int,
) -> Tuple[MultiLabelBinarizer, Dict[str, List[str]]]:
    df_a = df_terms[df_terms["aspect"] == aspect].copy()
    
    term_counts = df_a["term"].value_counts()
    selected_terms = term_counts[term_counts >= min_freq].index.tolist()
    selected_terms = selected_terms[:max_terms]
    
    logging.info(f"Aspect {aspect}: selected {len(selected_terms)} GO terms.")
    
    if not selected_terms:
        raise RuntimeError(f"No GO terms qualified for aspect {aspect}.")

    df_filtered = df_a[df_a["term"].isin(selected_terms)]
    grouped = df_filtered.groupby("EntryID")["term"].apply(list)
    protein_to_terms: Dict[str, List[str]] = grouped.to_dict()

    mlb = MultiLabelBinarizer(classes=selected_terms)
    mlb.fit([selected_terms]) 
    
    return mlb, protein_to_terms


# -----------------------------
# Training Data Construction
# -----------------------------

def build_train_xy_for_aspect(
    train_fasta_path: str,
    mlb: MultiLabelBinarizer,
    protein_to_terms: Dict[str, List[str]],
    sample_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(RANDOM_SEED + 13)
    target_proteins = set(protein_to_terms.keys())

    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []

    n_used = 0
    for pid, seq in read_fasta(train_fasta_path):
        if pid not in target_proteins:
            continue
        if sample_fraction < 1.0 and rng.random() > sample_fraction:
            continue

        feats = aa_features(seq)
        labels = protein_to_terms.get(pid, [])
        y_vec = mlb.transform([labels])[0].astype(np.int8)

        X_list.append(feats)
        Y_list.append(y_vec)
        n_used += 1

    if not X_list:
        raise RuntimeError("No training samples collected.")

    X = np.stack(X_list).astype(np.float32)
    Y = np.stack(Y_list).astype(np.int8)
    
    del X_list, Y_list
    gc.collect()
    return X, Y


# -----------------------------
# Model Training
# -----------------------------

def train_fast_model(X: np.ndarray, Y: np.ndarray) -> OneVsRestClassifier:
    logging.info(f"Training SGD OneVsRest: {X.shape[0]} samples, {Y.shape[1]} classes")
    
    base_clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=15,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )

    clf = OneVsRestClassifier(base_clf, n_jobs=-1)
    clf.fit(X, Y)

    del X, Y
    gc.collect()
    return clf


# -----------------------------
# Prediction
# -----------------------------

def predict_for_aspect(
    test_fasta_path: str,
    mlb: MultiLabelBinarizer,
    clf: OneVsRestClassifier,
) -> List[Tuple[str, str, float]]:
    results: List[Tuple[str, str, float]] = []
    classes = mlb.classes_

    batch_ids: List[str] = []
    batch_feats: List[np.ndarray] = []

    def flush_batch():
        nonlocal batch_ids, batch_feats, results
        if not batch_ids:
            return
        X = np.stack(batch_feats).astype(np.float32)
        probs = clf.predict_proba(X)

        for i, pid in enumerate(batch_ids):
            row = probs[i]
            mask = row >= PREDICTION_THRESHOLD
            if not np.any(mask):
                continue
            for term, p in zip(classes[mask], row[mask]):
                results.append((pid, term, float(p)))

        del X, probs, batch_ids, batch_feats
        gc.collect()
        batch_ids = []
        batch_feats = []

    for pid, seq in read_fasta(test_fasta_path):
        batch_ids.append(pid)
        batch_feats.append(aa_features(seq))
        if len(batch_ids) >= TEST_BATCH_SIZE:
            flush_batch()

    flush_batch()
    return results


# -----------------------------
# Main Pipeline
# -----------------------------

def run_pipeline(
    data_dir: str,
    output_path: str,
    sample_fraction: float = SAMPLE_FRACTION,
) -> None:
    set_random_seed(RANDOM_SEED)

    train_fasta_path = os.path.join(data_dir, "Train", "train_sequences.fasta")
    train_terms_path = os.path.join(data_dir, "Train", "train_terms.tsv")
    test_fasta_path = os.path.join(data_dir, "Test", "testsuperset.fasta")

    if not all(os.path.exists(p) for p in [train_fasta_path, train_terms_path, test_fasta_path]):
        raise FileNotFoundError("Missing data files.")

    logging.info(f"Data dir: {data_dir}, Output: {output_path}, Sample Fraction: {sample_fraction}")

    df_terms = load_train_terms(train_terms_path)
    all_results: List[Tuple[str, str, float]] = []

    for aspect, name in ONTOLOGIES.items():
        logging.info("=" * 40)
        logging.info(f"PROCESSING ONTOLOGY: {name} ({aspect})")
        logging.info("=" * 40)

        mlb, protein_to_terms = build_label_index(
            df_terms, aspect=aspect,
            min_freq=MIN_TERM_FREQUENCY, max_terms=MAX_TERMS_PER_ONTOLOGY,
        )

        X_train, Y_train = build_train_xy_for_aspect(
            train_fasta_path=train_fasta_path,
            mlb=mlb,
            protein_to_terms=protein_to_terms,
            sample_fraction=sample_fraction,
        )

        clf = train_fast_model(X_train, Y_train)

        logging.info(f"Predicting for {aspect}...")
        aspect_results = predict_for_aspect(
            test_fasta_path=test_fasta_path,
            mlb=mlb,
            clf=clf,
        )

        all_results.extend(aspect_results)
        del clf, mlb, protein_to_terms, aspect_results
        gc.collect()

    if not all_results:
        raise RuntimeError("No predictions generated.")

    df_sub = pd.DataFrame(all_results, columns=["ProteinID", "GO_term", "Score"])
    df_sub.sort_values(["ProteinID", "GO_term"], inplace=True)

    df_sub.to_csv(
        output_path, sep="\t", header=False, index=False, float_format="%.6f",
    )
    logging.info(f"Submission saved to {output_path} ({len(df_sub)} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CAFA 6 - Fast baseline")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-path", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sample-fraction", type=float, default=SAMPLE_FRACTION)
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(asctime)s] [%(levelname)s] %(message)s",
    )
    run_pipeline(args.data_dir, args.output_path, args.sample_fraction)


if __name__ == "__main__":
    main()