"""Baseline method implementations moved out of demo.py (unchanged behavior).

To benchmark one of these, point demo.run_task() at it, e.g.:
    from baselines import STL
    acc = STL(x_src, y_src, x_tar, y_tar, dim) * 100
"""
import sys

import numpy as np
import scipy.linalg
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

sys.path.extend(['base/classifier', 'data',
                 'transferlearning/code/traditional/TCA',
                 'transferlearning/code/traditional/CORAL'])

from TCA import TCA as TCALearner      # transferlearning/code/traditional/TCA/TCA.py
from CORAL import CORAL as CORALLearner  # transferlearning/code/traditional/CORAL/CORAL.py


# ---- base/classifier equivalents -------------------------------------------

def jdknn(x_train, y_train, x_test, y_test, k=5):
    """MATLAB base/classifier/jdknn.m: fitcknn with euclidean distance."""
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()
    clf = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    clf.fit(x_train, y_train)
    predict_label = clf.predict(x_test)
    accuracy = np.mean(predict_label == y_test)
    return predict_label, accuracy


def jdrf(x_train, y_train, x_test, y_test, n_trees=10):
    """Behavioral port of MATLAB jdrf.m using sklearn RandomForestClassifier.

    The options mirror TreeBagger's classification defaults used here, but the
    two libraries and their random-number streams are not bit-for-bit equal.
    """
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()
    clf = RandomForestClassifier(n_estimators=n_trees, max_features='sqrt',
                                 min_samples_leaf=1, bootstrap=True,
                                 n_jobs=-1, random_state=0)
    clf.fit(x_train, y_train)
    predict_label = clf.predict(x_test)
    accuracy = np.mean(predict_label == y_test)
    return predict_label, accuracy


def jdsvm(x_train, y_train, x_test, y_test, c=1, g=None, kernel_type=2):
    """Behavioral port of MATLAB jdsvm.m using sklearn's bundled libsvm.

    Kernel, C, gamma, and one-vs-one settings match; library versions and
    wrapper behavior can still yield different predictions.
    """
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()
    if g is None:
        g = 1.0 / x_train.shape[1]
    kernels = {0: 'linear', 1: 'poly', 2: 'rbf', 3: 'sigmoid'}
    clf = SVC(C=c, gamma=g, kernel=kernels[kernel_type])
    clf.fit(x_train, y_train)
    predict_label = clf.predict(x_test)
    accuracy = np.mean(predict_label == y_test)
    return predict_label, accuracy, None


# ---- methods ----------------------------------------------------------------

def TCA(x_src, x_tar, options):
    """Primal TCA with the same objective/options as MATLAB TCA.m.

    The Python implementation uses a full generalized eigensolver, whereas
    MATLAB TCA.m uses `eigs`; numerical projections can therefore differ.
    """
    learner = TCALearner(kernel_type=options['kernel_type'],
                         dim=options['dim'],
                         lamb=options['lambda'],
                         gamma=options['gamma'])
    x_src_new, x_tar_new = learner.fit(x_src, x_tar)
    return x_src_new, x_tar_new


def CORAL(x_src, x_tar):
    """MATLAB CORAL.m (transferlearning version): cov alignment, returns new source."""
    return CORALLearner().fit(x_src, x_tar)


def _pca_coeff(x):
    """MATLAB pca(x): coefficients of centered x, descending variance,
    D x min(n-1, D) columns."""
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    n_comp = min(x.shape[0] - 1, x.shape[1])
    return vt.T[:, :n_comp]


def _GFK_core(Q, Pt):
    """Port of GFK_core in GFK.m. Q = [Ps, null(Ps')] (D x N orthogonal),
    Pt: D x d target subspace. Uses an SVD-based GSVD of (A, B) which is
    exact here because [A; B] = Q'*Pt has orthonormal columns."""
    N = Q.shape[1]
    d = Pt.shape[1]
    QPt = Q.T @ Pt
    A = QPt[:d, :]
    B = QPt[d:, :]

    # GSVD: A = V1*Gam*W', B = V2*Sig*W' with Gam^2 + Sig^2 = I
    V1, gam, wt = np.linalg.svd(A)
    W = wt.T
    BW = B @ W
    sig = np.linalg.norm(BW, axis=0)
    V2 = BW / np.maximum(sig, 1e-20)
    V2 = -V2
    theta = np.real(np.arccos(np.clip(gam, -1.0, 1.0)))

    eps = 1e-20
    B1 = np.diag(0.5 * (1 + np.sin(2 * theta) / (2 * np.maximum(theta, eps))))
    B2 = np.diag(0.5 * ((np.cos(2 * theta) - 1) / (2 * np.maximum(theta, eps))))
    B3 = B2
    B4 = np.diag(0.5 * (1 - np.sin(2 * theta) / (2 * np.maximum(theta, eps))))

    # V2 (p x d) holds the first d columns of MATLAB's full V2; the remaining
    # columns multiply zero blocks of delta2 and can be dropped
    inner = np.zeros((N, N))
    inner[:d, :d] = V1 @ B1 @ V1.T
    inner[:d, d:] = V1 @ B2 @ V2.T
    inner[d:, :d] = V2 @ B3 @ V1.T
    inner[d:, d:] = V2 @ B4 @ V2.T
    G = Q @ inner @ Q.T
    return G


def _kernel_knn(M, Xr, Yr, Xt, Yt):
    """Port of my_kernel_knn in GFK.m: 1NN with kernel-induced distance."""
    Yr = np.asarray(Yr).ravel()
    Yt = np.asarray(Yt).ravel()
    MXr = Xr @ M
    MXt = Xt @ M
    d_r = np.einsum('ij,ij->i', MXr, Xr)
    d_t = np.einsum('ij,ij->i', MXt, Xt)
    prediction = np.empty(len(Yt))
    for s in range(0, len(Yt), 512):  # chunk to bound memory
        e = min(s + 512, len(Yt))
        dist = d_r[None, :] + d_t[s:e, None] - 2 * (MXt[s:e] @ Xr.T)
        prediction[s:e] = Yr[np.argmin(dist, axis=1)]
    accuracy = np.mean(prediction == Yt)
    return prediction, accuracy


def GFK(x_src, y_src, x_tar, y_tar, dim):
    """MATLAB GFK.m: [acc, G, Cls] = GFK(X_src, Y_src, X_tar, Y_tar, dim).
    dim <= 0.5 * n_feature."""
    Ps = _pca_coeff(x_src)
    Pt = _pca_coeff(x_tar)[:, :dim]
    Q = np.hstack((Ps, scipy.linalg.null_space(Ps.T)))
    G = _GFK_core(Q, Pt)
    Cls, acc = _kernel_knn(G, x_src, y_src, x_tar, y_tar)
    return acc, G, Cls


def STL(x_src, y_src, x_tar, y_tar, dim):
    """Behavioral port of STL.m (Stratified Transfer Learning, PerCom 2018).
    Majority voting (RF/SVM/KNN) -> candidates + residual,
    intra-class TCA transfer, 1NN on candidates, 1NN on residual. MATLAB and
    Python classifier/eigensolver implementations need not give identical
    scores on the same data. Target labels are used for scoring only.
    """
    y_src = np.asarray(y_src).ravel()
    y_tar = np.asarray(y_tar).ravel()
    label_set = np.unique(y_src)

    # voting
    predict_label_rf, _ = jdrf(x_src, y_src, x_tar, y_tar, 30)
    predict_label_svm, _, _ = jdsvm(x_src, y_src, x_tar, y_tar, 100)
    predict_label_knn, _ = jdknn(x_src, y_src, x_tar, y_tar, 3)

    label_voting = np.full(len(y_tar), -1.0)
    for i in range(len(y_tar)):
        if predict_label_rf[i] == predict_label_svm[i]:
            label_voting[i] = predict_label_rf[i]
        elif predict_label_rf[i] == predict_label_knn[i]:
            label_voting[i] = predict_label_rf[i]
        elif predict_label_svm[i] == predict_label_knn[i]:
            label_voting[i] = predict_label_svm[i]

    # get residual
    r_index = label_voting == -1
    x_tar_residual = x_tar[r_index, :]
    y_tar_residual = y_tar[r_index]

    # get candidate
    c_index = label_voting != -1
    x_tar_candidate = x_tar[c_index, :]
    y_tar_candidate = y_tar[c_index]
    label_candidate = label_voting[c_index]

    # in-class transfer
    x_src_new, y_src_new = [], []
    x_tar_candidate_new, y_tar_candidate_new = [], []
    x_tar_candidate_old = []
    for class_index in label_set:
        src_index_i = y_src == class_index
        x_src_i = x_src[src_index_i, :]
        y_src_i = y_src[src_index_i]
        tar_index_i = label_candidate == class_index
        x_tar_candidate_i = x_tar_candidate[tar_index_i, :]
        y_tar_candidate_i = y_tar_candidate[tar_index_i]
        if len(x_src_i) == 0 or len(x_tar_candidate_i) == 0:
            # MATLAB STL calls TCA for every source class; skipping empty
            # target candidate classes avoids fitting a zero-row target set.
            continue
        x_tar_candidate_old.append(x_tar_candidate_i)

        # TCA (intra-class transfer in STL), options as in STL.m
        tca_options = {'lambda': 0.1, 'dim': dim,
                       'kernel_type': 'primal', 'gamma': 0.1}
        x_src_new_i, x_tar_candidate_new_i = TCA(x_src_i, x_tar_candidate_i,
                                                 tca_options)
        x_src_new.append(x_src_new_i)
        y_src_new.append(y_src_i)
        x_tar_candidate_new.append(x_tar_candidate_new_i)
        y_tar_candidate_new.append(y_tar_candidate_i)

    x_src_new = np.vstack(x_src_new)
    y_src_new = np.concatenate(y_src_new)
    x_tar_candidate_new = np.vstack(x_tar_candidate_new)
    y_tar_candidate_new = np.concatenate(y_tar_candidate_new)
    x_tar_candidate_old = np.vstack(x_tar_candidate_old)

    # train model on new candidate (1NN as in STL.m)
    predicted_label_candidate, _ = jdknn(x_src_new, y_src_new,
                                         x_tar_candidate_new,
                                         y_tar_candidate_new, 1)
    # train model on old candidate and predict on residual
    predicted_label_residual, _ = jdknn(x_tar_candidate_old,
                                        predicted_label_candidate,
                                        x_tar_residual, y_tar_residual, 1)

    acc_stl = np.mean(
        np.concatenate([predicted_label_candidate, predicted_label_residual])
        == np.concatenate([y_tar_candidate_new, y_tar_residual]))
    return acc_stl