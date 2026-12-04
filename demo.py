"""Driver for cross-position HAR transfer, mirroring demo.m.

To switch methods, edit the single call in run_task() below, then run:
    python run_all_tasks.py
"""
import numpy as np
import scipy.io as sio

import sys
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier

from sklearn.svm import SVC
from sklearn.multiclass import OneVsOneClassifier


def zscore(x):
    """Exact equivalent of MATLAB's zscore(x) using sample std (ddof=1)."""
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0, ddof=1)
    sigma[sigma == 0] = 1.0
    return (x - mu) / sigma


def load_data(file_name, src_index, tar_index):
    # 1-based MATLAB cell array col_sets = {[1:81],[82:162],[163:243],[244:324],[325:405]};
    col_sets = {
        1: list(range(0, 81)),
        2: list(range(81, 162)),
        3: list(range(162, 243)),
        4: list(range(243, 324)),
        5: list(range(324, 405)),
    }
    src_set = col_sets[src_index]
    tar_set = col_sets[tar_index]

    if file_name == 'DSADS':
        mat = sio.loadmat('data/dsads.mat')
        data = mat['data_dsads']
        index = np.ones(data.shape[0], dtype=bool)  # my_change: keep all DSADS rows
        src_domain = data[np.ix_(index, src_set + [data.shape[1] - 2])]
        tar_domain = data[np.ix_(index, tar_set + [data.shape[1] - 2])]

    elif file_name == 'OPP':
        mat = sio.loadmat('data/opp_loco.mat')
        data_opp_loco = mat['data_opp_loco']
        index = np.ones(data_opp_loco.shape[0], dtype=bool)  # my_change: keep all OPP rows and subjects
        data = data_opp_loco[index, :]  # my_change
        src_domain = data[:, src_set + [data.shape[1] - 3]]
        tar_domain = data[:, tar_set + [data.shape[1] - 3]]

    elif file_name == 'PAMAP':
        mat = sio.loadmat('data/pamap.mat')
        data = mat['data_pamap']
        index = np.ones(data.shape[0], dtype=bool)  # my_change: keep all PAMAP rows
        src_domain = data[np.ix_(index, src_set + [data.shape[1] - 2])]
        tar_domain = data[np.ix_(index, tar_set + [data.shape[1] - 2])]

    else:
        raise ValueError(f"Unsupported file_name: {file_name}")

    return src_domain, tar_domain

# ---- driver: edit this call to switch methods --------------------------------

#VBGMM-OT-HAR: original 4-class path + our multiclass extension (authors' code untouched)
# def run_task(x_src, y_src, x_tar, y_tar, dim):
#     sys.path.insert(0, str(Path(__file__).resolve().parent / "research" / "VBGMM-OT-HAR"))
#     from main_cm import VerdictFGW, PAPER_PARAMS_GOLDEN, temporal_smoothing #dim 30 instead of authors 50
#     import warnings
#     import ot
#     from scipy.spatial.distance import cdist
#     from sklearn.mixture import BayesianGaussianMixture
#     from sklearn.preprocessing import StandardScaler, Normalizer
#     from sklearn.decomposition import PCA
#     from sklearn.cluster import KMeans

#     params = dict(PAPER_PARAMS_GOLDEN)
#     params['smooth_win'] = 1  # rows are shuffled, temporal smoothing off
#     seed = 42
#     y_tar = np.ravel(y_tar)

#     source_classes, y_s = np.unique(np.ravel(y_src), return_inverse=True)
#     n_classes = len(source_classes)

#     if n_classes == 4:
#         with warnings.catch_warnings(record=True) as caught:
#             warnings.simplefilter('always')
#             prediction = VerdictFGW(params, seed=seed).fit_predict(x_src, y_s, x_tar, None)
#         if any('numItermax reached before optimality' in str(w.message) for w in caught):
#             raise RuntimeError('POT EMD solver hit its iteration limit; score invalid')
#         prediction = source_classes[np.asarray(prediction).astype(int)]
#         return np.mean(prediction == y_tar) * 100

#     # multiclass extension: same pipeline, 7 clusters per class as in the paper (28 = 4 * 7)
#     total_clusters = 7 * n_classes
#     scaler = StandardScaler()
#     x_src = scaler.fit_transform(x_src)
#     x_tar = scaler.fit_transform(x_tar)
#     pca = PCA(n_components=min(int(params['pca_dim']), x_src.shape[1]), whiten=False)
#     x_src = pca.fit_transform(x_src)
#     x_tar = pca.transform(x_tar)
#     normalizer = Normalizer(norm='l2')
#     x_src = normalizer.fit_transform(x_src)
#     x_tar = normalizer.transform(x_tar)

#     means_s, weights_s, classes_s = [], [], []
#     for cls in range(n_classes):
#         x_class = x_src[y_s == cls]
#         gmm = BayesianGaussianMixture(
#             n_components=7, covariance_type='diag', max_iter=500, n_init=10,
#             random_state=seed, weight_concentration_prior=1e-3, reg_covar=0.01
#         )
#         gmm.fit(x_class)
#         means_s.append(gmm.means_)
#         weights_s.append(gmm.weights_ * (len(x_class) / len(x_src)))
#         classes_s.extend([cls] * 7)
#     means_s = np.vstack(means_s)
#     weights_s = np.hstack(weights_s)
#     weights_s /= np.sum(weights_s)
#     classes_s = np.asarray(classes_s)

#     kmeans = KMeans(n_clusters=total_clusters, random_state=seed, n_init=30)
#     kmeans.fit(x_tar)
#     means_t, labels_t = kmeans.cluster_centers_, kmeans.labels_
#     weights_t = np.full(total_clusters, 1.0 / total_clusters)

#     c_source = cdist(means_s, means_s, metric='sqeuclidean')
#     c_source /= c_source.max()
#     c_target = cdist(means_t, means_t, metric='sqeuclidean')
#     c_target /= c_target.max()
#     cross_cost = cdist(means_s, means_t, metric='sqeuclidean')
#     cross_cost /= cross_cost.max()

#     coupling = ot.sinkhorn(weights_s, weights_t, cross_cost, params['lambda1'], numItermax=5000)
#     predicted_cluster_classes = classes_s[np.argmax(coupling, axis=0)]
#     class_weight = params['class_w']
#     with warnings.catch_warnings(record=True) as caught:
#         warnings.simplefilter('always')
#         for _ in range(int(params['n_iter'])):
#             class_cost = np.zeros_like(cross_cost)
#             confident = np.max(coupling, axis=0) > params['conf_thresh']
#             for target_cluster in range(total_clusters):
#                 if confident[target_cluster]:
#                     class_cost[:, target_cluster] = (classes_s != predicted_cluster_classes[target_cluster]).astype(float)
#             total_cost = (1.0 - class_weight) * cross_cost + class_weight * class_cost
#             if total_cost.max() > 0:
#                 total_cost /= total_cost.max()
#             coupling = ot.gromov.fused_gromov_wasserstein(
#                 total_cost, c_source, c_target, weights_s, weights_t, 'square_loss',
#                 alpha=params['alpha'], verbose=False
#             )
#             predicted_cluster_classes = classes_s[np.argmax(coupling, axis=0)]
#     if any('numItermax reached before optimality' in str(w.message) for w in caught):
#         raise RuntimeError('POT EMD solver hit its iteration limit; score invalid')

#     prediction_encoded = np.asarray([classes_s[np.argmax(coupling[:, labels_t[j]])] for j in range(len(x_tar))])
#     prediction_encoded = temporal_smoothing(prediction_encoded, int(params['smooth_win']))
#     prediction = source_classes[prediction_encoded.astype(int)]
#     return np.mean(prediction == y_tar) * 100

    # def run_task(x_src, y_src, x_tar, y_tar, dim): #VBGMM-OT og
    # sys.path.insert(0, str(Path(__file__).resolve().parent / "research" / "VBGMM-OT-HAR"))
    # from main_cm import VerdictFGW, PAPER_PARAMS_GOLDEN

    # classes = np.unique(np.concatenate([y_src, y_tar]))
    # y_s = np.searchsorted(classes, y_src)
    # y_t = np.searchsorted(classes, y_tar)

    # params = dict(PAPER_PARAMS_GOLDEN)
    # params['smooth_win'] = 1

    # prediction = VerdictFGW(params).fit_predict(x_src, y_s, x_tar, y_t)
    # return np.mean(prediction == y_t) * 100

import os
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "transferlearning" / "code" / "traditional" / "sot"))
from SOT import SOT

def run_task(x_src, y_src, x_tar, y_tar, dim):
    # SOT.gmm_source requires contiguous 0..n_classes-1 labels
    # (your datasets use 1-based / non-contiguous IDs like OPP [1,2,4,5] and PAMAP [1..7,12,13,16,17,24])
    classes, y_s = np.unique(np.ravel(y_src), return_inverse=True)
    y_t = np.searchsorted(classes, np.ravel(y_tar))

    # Fresh temp directory per task so SOT's file cache doesn't reuse task 1's GMM across all 11 tasks
    with tempfile.TemporaryDirectory() as tmpdir:
        root_dir = tmpdir + os.sep
        s_path = os.path.join(tmpdir, 'src_gmm.json')
        t_path = os.path.join(tmpdir, 'tar_gmm.json')
        t_model_path = os.path.join(tmpdir, 'tar_gmm.joblib')

        # Defaults from SOT.py (d=200, reg_e=0.1, reg_cl=0.1, reg_ce=0.1);
        # sot/main.py uses d=19, reg_e=0.5, reg_cl=1, reg_ce=3
        sot = SOT(root_dir=root_dir, d=200, reg_e=0.1, reg_cl=0.1, reg_ce=0.1)
        _, acc = sot.fit_predict(x_src, y_s, x_tar, y_t,
                                 s_path, 'src', t_path, t_model_path, 'tar')
    return float(acc)  # [0, 1] like STL; multiply by 100 if you want percentage

if __name__ == '__main__':
    file_name = 'OPP'          # 'OPP' | 'DSADS' | 'PAMAP'
    dim = 30                   # < 81
    # Use i and j to denote the different body positions in each dataset
    # 'DSADS', 2, 3;   % RA  -> LA
    # 'DSADS', 4, 5;   % RL  -> LL
    # 'OPP',   2, 4;   % RUA -> LUA
    # 'OPP',   3, 5;   % RLA -> LLA
    # 'DSADS', 2, 1;   % RA  -> T
    # 'PAMAP', 1, 2;   % H   -> C
    # 'OPP',   3, 1;   % RLA -> T
    # 'OPP',   2, 1;   % RUA -> T

    np.random.seed(0)
    for i in range(2, 3):      # for i = 2 : 2
        for j in range(1, 2):  # for j = 1 : 1
            if i == j:
                continue
            src_domain, tar_domain = load_data(file_name, i, j)
            seq1 = np.random.permutation(src_domain.shape[0])
            seq2 = np.random.permutation(tar_domain.shape[0])
            r_source_domain = src_domain[seq1, :]
            r_target_domain = tar_domain[seq2, :]

            x_src = zscore(r_source_domain[:, :-1])
            y_src = r_source_domain[:, -1]
            x_tar = zscore(r_target_domain[:, :-1])
            y_tar = r_target_domain[:, -1]

            acc = run_task(x_src, y_src, x_tar, y_tar, dim)
            print(f'Acc: {acc:.2f}')