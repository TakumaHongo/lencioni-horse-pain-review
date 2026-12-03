"""Region classifiers: nested M-prefix CV on TRAIN ONLY, then refit on all train."""
import argparse
import itertools
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (REGIONS, environment, identity, load_features, metrics, new_output,
                    sha256, write_json, write_jsonl)


def make_model(params):
    return make_pipeline(StandardScaler(), SVC(**params, gamma="scale", class_weight="balanced", random_state=42))


def select_params(x, y, groups, candidates):
    scores = []
    if len(set(groups)) < 2:
        raise ValueError("Insufficient M-prefix groups for validation")
    splits = []
    for held in sorted(set(groups)):
        tr, va = groups != held, groups == held
        if set(y[tr]) != {0, 1, 2}:
            raise ValueError(f"Training fold holding out {held} lacks a class")
        # Some groups contain no examples of a class. Score only classes
        # represented in the held-out group, while fitting all three classes.
        supported = np.unique(y[va]).tolist()
        splits.append((held, tr, va, supported))
    for params in candidates:
        folds = []
        for held, tr, va, supported in splits:
            model = make_model(params).fit(x[tr], y[tr])
            score = f1_score(y[va], model.predict(x[va]), labels=supported, average="macro", zero_division=0)
            folds.append({"held_out_group": held, "supported_labels": supported, "macro_f1": float(score)})
        scores.append({"params": params, "mean_group_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),
                       "fold_scores": [f["macro_f1"] for f in folds], "folds": folds})
    # Deterministic tie break: candidate order, never test performance.
    best = max(range(len(scores)), key=lambda i: scores[i]["mean_group_macro_f1"])
    return candidates[best], scores


def train(manifest, feature_path, output, candidates):
    rows, x, provenance = load_features(feature_path, manifest, "train")
    manifest_hash = sha256(manifest)
    models, reports, predictions = {}, {}, []
    for region in REGIONS.values():
        idx = np.asarray([i for i, r in enumerate(rows) if r["region"] == region])
        rr = [rows[i] for i in idx]
        xx = x[idx]
        y = np.asarray([r["score"] for r in rr])
        groups = np.asarray([r["group_id"] for r in rr])
        oof = np.full(len(y), -1, dtype=int)
        outer_reports = []
        for held in sorted(set(groups)):
            tr, va = groups != held, groups == held
            params, search = select_params(xx[tr], y[tr], groups[tr], candidates)
            model = make_model(params).fit(xx[tr], y[tr])
            oof[va] = model.predict(xx[va])
            outer_reports.append({"held_out_group": held, "selected": params, "inner_search": search,
                                  "metrics": metrics(y[va], oof[va].tolist())})
        final_params, search = select_params(xx, y, groups, candidates)
        models[region] = make_model(final_params).fit(xx, y)
        for r, pred in zip(rr, oof):
            predictions.append({**identity(r, manifest_hash), "model": "A_classifier",
                                "predicted_score": int(pred), "status": "ok", "evaluation_role": "nested_development_oof"})
        reports[region] = {"selected": final_params, "final_search": search,
                           "development_oof_metrics": metrics(y, oof.tolist()), "outer_folds": outer_reports}
    out = new_output(output)
    with (out / "classifiers.pkl").open("wb") as f:
        pickle.dump({"models": models, "manifest_sha256": manifest_hash, "features_provenance": provenance}, f)
    predictions.sort(key=lambda r: r["sample_id"])
    write_jsonl(out / "development_predictions.jsonl", predictions)
    write_json(out / "selection.json", reports)
    write_json(out / "run.json", {"environment": environment(), "manifest_sha256": manifest_hash,
                                   "features_provenance": provenance, "selection_split": "train",
                                   "validation": "nested_leave_one_M_prefix_group_out",
                                   "selection_metric": "mean_group_macro_f1_over_classes_present_in_each_validation_group",
                                   "group_identity_verified": False, "test_evaluated": False})
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True, help="train-only DINO NPZ")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c-grid", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    ap.add_argument("--kernels", nargs="+", choices=["linear", "rbf"], default=["linear"])
    args = ap.parse_args()
    if any(c <= 0 for c in args.c_grid):
        raise ValueError("C must be positive")
    candidates = [{"kernel": k, "C": c} for k, c in itertools.product(args.kernels, args.c_grid)]
    reports = train(args.manifest, args.features, args.out, candidates)
    print({r: d["selected"] for r, d in reports.items()})


if __name__ == "__main__":
    main()
