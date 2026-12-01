"""Run all tasks through demo.py.

Change the method in demo.run_task(), then run:  python run_all_tasks.py
Each task is shuffled with a fixed seed, so every method gets the same data.
"""
import csv
import numpy as np
import scipy.io as sio
import demo

# (dataset, source position, target position, task name)
TASKS = [
    ('DSADS', 2, 3, 'DSADS RA->LA'),
    ('DSADS', 4, 5, 'DSADS RL->LL'),
    ('OPP',   2, 4, 'OPP RUA->LUA'),
    ('OPP',   3, 5, 'OPP RLA->LLA'),
    ('DSADS', 2, 1, 'DSADS RA->T'),
    ('PAMAP', 1, 2, 'PAMAP H->C'),
    ('OPP',   3, 1, 'OPP RLA->T'),
    ('OPP',   2, 1, 'OPP RUA->T'),
]
# cross-dataset: torso (position 1) of each dataset
CROSS_TASKS = [
    ('PAMAP', 'OPP',   'PAMAP2->OPP T->T'),
    ('DSADS', 'PAMAP', 'DSADS->PAMAP T->T'),
    ('OPP',   'DSADS', 'OPP->DSADS T->T'),
]


def load_cross(file_name):
    """demo_cross.m load_data: position-1 columns + last column as label."""
    if file_name == 'DSADS':
        data = sio.loadmat('data/cross_dsads.mat')['data_dsads']
    elif file_name == 'OPP':
        data = sio.loadmat('data/cross_opp.mat')['data_opp']
    elif file_name == 'PAMAP':
        data = sio.loadmat('data/cross_pamap.mat')['data_pamap'].copy()
        pamap_to_common = np.array([4, 3, 1, 2])  # my_change in demo_cross.m
        data[:, -1] = pamap_to_common[data[:, -1].astype(int) - 1]
    else:
        raise ValueError(file_name)
    return data[:, list(range(81)) + [data.shape[1] - 1]]


all_tasks = []
for file_name, i, j, name in TASKS:
    src_domain, tar_domain = demo.load_data(file_name, i, j)
    all_tasks.append((src_domain, tar_domain, name))
for src_name, tar_name, name in CROSS_TASKS:
    all_tasks.append((load_cross(src_name), load_cross(tar_name), name))

dim = 30
rows = []

for number, (src_domain, tar_domain, name) in enumerate(all_tasks, start=1):
    np.random.seed(number)  # same shuffle for this task on every run
    seq1 = np.random.permutation(len(src_domain))
    seq2 = np.random.permutation(len(tar_domain))
    src = src_domain[seq1]
    tar = tar_domain[seq2]
    x_src = demo.zscore(src[:, :-1])
    y_src = src[:, -1]
    x_tar = demo.zscore(tar[:, :-1])
    y_tar = tar[:, -1]

    acc = demo.run_task(x_src, y_src, x_tar, y_tar, dim)

    print(name, 'Acc:', round(acc, 2), flush=True)
    rows.append([name, round(acc, 2)])

with open('results_demo.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Task', 'Accuracy'])
    writer.writerows(rows)