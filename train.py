"""Reproduce GrainLab. Run python train.py from the extracted project."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import arff
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from scratch import Logistic
from neighbors import Neighbors

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
LABELS = ["Osmancik", "Cammeo"]
HASH = "1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665"
# Predefined model grids. First value is the reference setting for the comparison.
GRIDS = {
    "Majority": [None],
    "Scratch logistic": [0.001, 100, 1, 0.1, 0.01, 0.0001, 0.00001, 0.000001],
    "Gaussian NB": [1e-9, 0.01, 0.1],
    "KNN": [5, 1, 15, 31, 61],
    "Decision tree": [None, 1, 2, 3, 4, 6, 8, 12],
    "Random forest": [None, 3, 6, 10],
    "RBF SVM": [1, 0.1, 10, 100],
}


def load():
    path = ROOT / "data" / "Rice_Cammeo_Osmancik.arff"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("Expected the original UCI ARFF file. Check line endings.")
    rows, metadata = arff.loadarff(str(path))
    names = metadata.names()[:-1]
    X = np.column_stack([rows[f] for f in names])
    y = np.array([LABELS.index(v.decode()) for v in rows["Class"]])
    assert X.shape == (3810, 7) and np.isfinite(X).all()
    assert len(np.unique(X, axis=0)) == len(y)
    return X, y, names


def make(name, parameter):
    factories = {
        "Majority": lambda: DummyClassifier(strategy="most_frequent"),
        "Scratch logistic": lambda: Logistic(parameter),
        "Gaussian NB": lambda: GaussianNB(var_smoothing=parameter),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=parameter),
        "Decision tree": lambda: DecisionTreeClassifier(max_depth=parameter, random_state=SEED),
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=120, max_depth=parameter, random_state=SEED, n_jobs=1),
        "RBF SVM": lambda: SVC(C=parameter, gamma="scale"),
    }
    return factories[name]()


def prepare(train, valid, y, k, scale=True):
    # Every learned transform is fitted only on the current training rows.
    imputer = SimpleImputer(strategy="median").fit(train)
    a, b = imputer.transform(train), imputer.transform(valid)
    select = SelectKBest(f_classif, k=k).fit(a, y)
    a, b = select.transform(a), select.transform(b)
    scaler = StandardScaler().fit(a)
    if scale:
        a, b = scaler.transform(a), scaler.transform(b)
    return a, b, select, scaler


def table(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def macro(y, prediction):
    return float(f1_score(y, prediction, average="macro"))


def evaluate(X, y, folds, name, param, k, scale=True):
    train_scores, valid_scores = [], []
    scores = np.zeros(len(y))
    for train, valid in folds:
        a, b, _, _ = prepare(X[train], X[valid], y[train], k, scale)
        model = make(name, param).fit(a, y[train])
        train_scores.append(macro(y[train], model.predict(a)))
        valid_scores.append(macro(y[valid], model.predict(b)))
        if name == "Scratch logistic":
            scores[valid] = model.predict_proba(b)[:, 1]
    row = dict(model=name, parameter=param, k=k, scaled=scale,
               train=float(np.mean(train_scores)), validation=float(np.mean(valid_scores)),
               sd=float(np.std(valid_scores, ddof=1)))
    row.update({f"fold_{i+1}": v for i, v in enumerate(valid_scores)})
    return row, scores


def review(y, p, cutoff):
    accept = np.maximum(p, 1 - p) >= cutoff
    error = (p >= 0.5) != y
    return dict(cutoff=cutoff, coverage=float(accept.mean()), routed=int(accept.sum()),
                errors=int(error[accept].sum()), reviewed=int((~accept).sum()),
                routed_accuracy=float(1 - error[accept].mean()) if accept.any() else None)


def main():
    OUT.mkdir(exist_ok=True)
    raw, labels, names = load()
    dev, test = train_test_split(np.arange(len(labels)), test_size=0.2,
                                 random_state=SEED, stratify=labels)
    X, y = raw[dev], labels[dev]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    membership = np.zeros(len(raw), int)
    for i, (_, valid) in enumerate(folds):
        membership[dev[valid]] = i + 1
    table("split.csv", [dict(row=i+1, fold=int(f) if f else "test")
                        for i, f in enumerate(membership)])
    grid, winners, oof = [], [], {}
    for name, params in GRIDS.items():
        group = []
        for k in ([7, 5, 3, 1] if name != "Majority" else [7]):
            for param in params:
                row, scores = evaluate(X, y, folds, name, param, k)
                group.append(row)
                if name == "Scratch logistic":
                    oof[(k, param)] = scores
        best = max(group, key=lambda r: (r["validation"], -r["k"]))
        winners.append(best)
        grid.extend(group)
        print(name, best["parameter"], best["k"], round(best["validation"], 5), flush=True)
    table("grid.csv", grid)
    table("comparison.csv", winners)
    knn_checks = []
    for i, (train, valid) in enumerate(folds):
        a, b, _, _ = prepare(X[train], X[valid], y[train], winners[3]["k"])
        neighbors = winners[3]["parameter"]
        actual = Neighbors(neighbors).fit(a, y[train]).predict(b)
        ref = make("KNN", neighbors).fit(a, y[train]).predict(b)
        knn_checks.append(dict(fold=i+1, n=len(b), macro_f1=macro(y[valid], actual),
                               disagreements=int((ref != actual).sum())))
    table("scratch_knn.csv", knn_checks)
    table("scaling.csv", [evaluate(X, y, folds, "KNN", 5, 7, scale)[0]
                          for scale in (False, True)])
    chosen = winners[1]
    k, penalty = chosen["k"], chosen["parameter"]
    scores = oof[k, penalty]
    options = [review(y, scores, c) for c in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)]
    # Aim to route at least 85% of samples, then maximize accuracy among those routed.
    policy = max((r for r in options if r["coverage"] >= 0.85),
                 key=lambda r: (r["routed_accuracy"], r["coverage"]))
    table("policy.csv", options)
    table("oof.csv", [dict(row=i+1, actual=LABELS[t], p_cammeo=p)
                      for i, t, p in zip(dev, y, scores)])
    # Fixed deployment family for inspectable additive predictions. Tune k and lambda.
    # Only now evaluate the chosen model and review policy on untouched rows.
    a, b, selector, scaler = prepare(X, raw[test], y, k)
    model = Logistic(penalty).fit(a, y)
    p = model.predict_proba(b)[:, 1]
    yt, pred = labels[test], (p >= 0.5).astype(int)
    cutoff = policy["cutoff"]
    selected = selector.get_support(indices=True)
    outside = ((raw[test][:, selected] < X[:, selected].min(0)) |
               (raw[test][:, selected] > X[:, selected].max(0))).any(axis=1)
    route = (~outside) & (np.maximum(p, 1-p) >= cutoff)
    metrics = dict(accuracy=accuracy_score(yt, pred), macro_f1=macro(yt, pred),
                   auc=roc_auc_score(yt, p), brier=brier_score_loss(yt, p),
                   matrix=confusion_matrix(yt, pred).tolist(),
                   classes=classification_report(yt, pred, target_names=LABELS, output_dict=True),
                   review=review(yt, p, cutoff))
    metrics["app"] = dict(routed=int(route.sum()), reviewed=int((~route).sum()),
                          outside=int(outside.sum()), errors=int((pred[route] != yt[route]).sum()),
                          routed_accuracy=accuracy_score(yt[route], pred[route]))
    # Check equivalence with the sum-loss convention used by sklearn.
    ref = LogisticRegression(C=1/(len(y)*penalty), tol=1e-11, max_iter=2000).fit(a, y)
    delta = np.max(np.abs(ref.predict_proba(a)[:, 1] - model.predict_proba(a)[:, 1]))
    rng = np.random.default_rng(SEED)
    samples = [macro(yt[idx], pred[idx]) for idx in
               rng.integers(0, len(yt), size=(2000, len(yt)))]
    metrics["bootstrap_95"] = np.quantile(samples, [0.025, 0.975]).tolist()
    table("test.csv", [dict(row=i+1, actual=LABELS[t], predicted=LABELS[q],
                            p_cammeo=s, review=max(s, 1-s) < cutoff, app_review=not accept)
                        for i, t, q, s, accept in zip(test, yt, pred, p, route)])
    # Illustrative specimens from development only. No test-driven examples.
    examples = []
    for target in (0.96, 0.05, 0.5):
        j = np.argmin(abs(model.predict_proba(a)[:, 1] - target))
        examples.append(dict(row=int(dev[j])+1, values=X[j, selected].tolist()))
    export = dict(names=[names[i] for i in selected], mean=scaler.mean_.tolist(),
                  scale=scaler.scale_.tolist(), weight=model.coef_.tolist(),
                  bias=float(model.intercept_), cutoff=cutoff, examples=examples,
                  low=X[:, selected].min(0).tolist(), high=X[:, selected].max(0).tolist())
    results = dict(features=names, counts=np.bincount(y).tolist(), metrics=metrics,
                   history=model.history, max_reference_error=float(delta),
                   anova=selector.scores_.tolist(), corr=np.corrcoef(X.T).tolist(),
                   class_means=[X[y == i].mean(0).tolist() for i in range(2)])
    for filename, obj in [("model", export), ("summary", results)]:
        (OUT / (filename + ".json")).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(metrics)
    from build import build
    build()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
