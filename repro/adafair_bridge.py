"""Standalone AdaFair bridge — runs INSIDE the isolated sklearn<1.4 venv.

AdaFair 0.1.5 depends on pre-1.4 scikit-learn AdaBoost internals that the main
environment's scikit-learn (>=1.6) has removed. Rather than patch the vendored
package (which risks a silently-unfaithful reproduction), we run the genuine
AdaFair in a dedicated venv and exchange arrays over a temp .npz file.

This module imports ONLY numpy + adafair, so it must never import `repro`.

Protocol:
    <isolated-python> -m adafair_bridge  IN.npz  OUT.npz
where IN.npz holds Xtr, ytr, s_tr, Xte, s_te, seed, n_estimators (s_* are the
binarised protected attribute, 1=priv/0=unpriv); OUT.npz receives `score`
(P(y=1) on the test set). The protected attribute is appended as a feature
column and referenced via saIndex/saValue=0 (the unprivileged group).
"""
import sys

import numpy as np


def main(in_path, out_path):
    from adafair import AdaFair

    d = np.load(in_path, allow_pickle=False)
    Xtr = np.column_stack([d["Xtr"], d["s_tr"]]).astype(float)
    Xte = np.column_stack([d["Xte"], d["s_te"]]).astype(float)
    # AdaFair internally uses {-1, +1} labels (confusion_matrix labels=[-1,1],
    # weight updates check y==−1); passing {0,1} silently breaks boosting.
    ytr = np.where(d["ytr"] == 0, -1, 1).astype(int)
    sa_idx = Xtr.shape[1] - 1
    seed = int(d["seed"]) if "seed" in d else 0
    n_est = int(d["n_estimators"]) if "n_estimators" in d else 200

    clf = AdaFair(n_estimators=n_est, saIndex=sa_idx, saValue=0,
                  random_state=seed)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    # proba[:,1] = P(y=+1), which corresponds to our positive class (original 1).
    score = np.asarray(proba)[:, 1] if proba.ndim == 2 else np.asarray(proba).ravel()
    np.savez(out_path, score=score.astype(float))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python -m adafair_bridge IN.npz OUT.npz", file=sys.stderr)
        raise SystemExit(2)
    main(sys.argv[1], sys.argv[2])
