%% Run all tasks through demo.m (mirroring run_all_tasks.py).
%
% Change the method in run_task() inside demo.m, then run:  demo_cross
% Change dims below to test a single dimension (e.g. 30) or sweep multiple
% dimensions (e.g. [10, 20, 30, 40]).
% Each task is shuffled with a fixed seed, so every method/dim gets the same data.

clear;

dims = [30];   % e.g. 30 or [10, 20, 30, 40] (< 81; <= 40 for GFK)
assert(~isempty(dims) && all(dims >= 1 & dims < 81 & floor(dims) == dims), ...
    'dims must contain positive integers < 81.');

repo_dir = fileparts(mfilename('fullpath'));
if isempty(repo_dir)
    repo_dir = pwd;
end
addpath(repo_dir, '-begin');
addpath(fullfile(repo_dir, 'data'), '-begin');

% Within-dataset tasks: {dataset, src_pos, tar_pos, task_name}
within_tasks = { ...
    'DSADS', 2, 3, 'DSADS RA->LA'; ...
    'DSADS', 4, 5, 'DSADS RL->LL'; ...
    'OPP',   2, 4, 'OPP RUA->LUA'; ...
    'OPP',   3, 5, 'OPP RLA->LLA'; ...
    'DSADS', 2, 1, 'DSADS RA->T'; ...
    'PAMAP', 1, 2, 'PAMAP H->C'; ...
    'OPP',   3, 1, 'OPP RLA->T'; ...
    'OPP',   2, 1, 'OPP RUA->T' ...
};

% Cross-dataset tasks (position 1 of each dataset): {src_dataset, tar_dataset, src_pos, tar_pos, task_name}
cross_tasks = { ...
    'PAMAP', 'OPP',   1, 1, 'PAMAP2->OPP T->T'; ...
    'DSADS', 'PAMAP', 1, 1, 'DSADS->PAMAP T->T'; ...
    'OPP',   'DSADS', 1, 1, 'OPP->DSADS T->T' ...
};

% Load all datasets once and build the 11-task list
cache = struct();
num_within = size(within_tasks, 1);
num_cross  = size(cross_tasks, 1);
num_tasks  = num_within + num_cross;
all_tasks  = cell(num_tasks, 3);

for k = 1 : num_within
    ds = within_tasks{k, 1};
    [src_dom, cache] = extract_domain(cache, repo_dir, 'within', ds, within_tasks{k, 2});
    [tar_dom, cache] = extract_domain(cache, repo_dir, 'within', ds, within_tasks{k, 3});
    all_tasks(k, :) = {src_dom, tar_dom, within_tasks{k, 4}};
end

for k = 1 : num_cross
    [src_dom, cache] = extract_domain(cache, repo_dir, 'cross', cross_tasks{k, 1}, cross_tasks{k, 3});
    [tar_dom, cache] = extract_domain(cache, repo_dir, 'cross', cross_tasks{k, 2}, cross_tasks{k, 4});
    all_tasks(num_within + k, :) = {src_dom, tar_dom, cross_tasks{k, 5}};
end

% Pre-shuffle and z-score each task with its fixed seed
prepared = cell(num_tasks, 5);
for number = 1 : num_tasks
    src_domain = all_tasks{number, 1};
    tar_domain = all_tasks{number, 2};
    rng(number);  % same shuffle for this task on every run
    seq1 = randperm(size(src_domain, 1));
    seq2 = randperm(size(tar_domain, 1));
    src = src_domain(seq1, :);
    tar = tar_domain(seq2, :);
    prepared{number, 1} = zscore(src(:, 1:end - 1));
    prepared{number, 2} = src(:, end);
    prepared{number, 3} = zscore(tar(:, 1:end - 1));
    prepared{number, 4} = tar(:, end);
    prepared{number, 5} = all_tasks{number, 3};
end

% Run all tasks across all requested dimensions via demo.m
num_dims = numel(dims);
results = zeros(num_tasks, num_dims);

for d_idx = 1 : num_dims
    dim = dims(d_idx);
    fprintf('\n=== dim = %d ===\n', dim);
    for number = 1 : num_tasks
        rng(number);  % keep method-internal RNG reproducible across dims/runs
        acc = demo(prepared{number, 1}, prepared{number, 2}, ...
                   prepared{number, 3}, prepared{number, 4}, dim);
        results(number, d_idx) = round(acc, 2);
        fprintf('%-18s Acc: %.2f\n', prepared{number, 5}, results(number, d_idx));
    end
    fprintf('Mean (dim=%d):     %.2f\n', dim, mean(results(:, d_idx)));
end

% Save CSV (Task,Accuracy for single dim; Task,dim_<d>... for multiple dims)
task_names = prepared(:, 5);
if num_dims == 1
    T = table(task_names, results(:, 1), 'VariableNames', {'Task', 'Accuracy'});
else
    dim_cols = arrayfun(@(d) sprintf('dim_%d', d), dims, 'UniformOutput', false);
    dim_cols = matlab.lang.makeUniqueStrings(dim_cols);
    T = array2table(results, 'VariableNames', dim_cols);
    T = addvars(T, task_names, 'Before', 1, 'NewVariableNames', 'Task');
    fprintf('\n=== Summary ===\n');
    disp(T);
end

out_csv = fullfile(repo_dir, 'results_demo_matlab.csv');
writetable(T, out_csv);
fprintf('Saved results to %s\n', out_csv);


function [domain, cache] = extract_domain(cache, repo_dir, kind, file_name, pos_index)
% Load and cache dataset matrix, then slice one body-position (81 features + label).
    col_sets = {[1:81], [82:162], [163:243], [244:324], [325:405]};
    pos_set = col_sets{pos_index};
    cache_key = [kind '_' file_name];

    if ~isfield(cache, cache_key)
        switch cache_key
            case 'within_DSADS'
                s = load(fullfile(repo_dir, 'data', 'dsads.mat'), 'data_dsads');
                mat = s.data_dsads;
                label_col = size(mat, 2) - 1;
            case 'within_OPP'
                s = load(fullfile(repo_dir, 'data', 'opp_loco.mat'), 'data_opp_loco');
                mat = s.data_opp_loco;
                label_col = size(mat, 2) - 2;
            case 'within_PAMAP'
                s = load(fullfile(repo_dir, 'data', 'pamap.mat'), 'data_pamap');
                mat = s.data_pamap;
                label_col = size(mat, 2) - 1;
            case 'cross_DSADS'
                s = load(fullfile(repo_dir, 'data', 'cross_dsads.mat'), 'data_dsads');
                mat = s.data_dsads;
                label_col = size(mat, 2);
            case 'cross_OPP'
                s = load(fullfile(repo_dir, 'data', 'cross_opp.mat'), 'data_opp');
                mat = s.data_opp;
                label_col = size(mat, 2);
            case 'cross_PAMAP'
                s = load(fullfile(repo_dir, 'data', 'cross_pamap.mat'), 'data_pamap');
                mat = s.data_pamap;
                pamap_to_common = [4 3 1 2];
                mat(:, end) = pamap_to_common(mat(:, end));
                label_col = size(mat, 2);
            otherwise
                error('Unsupported dataset spec: %s', cache_key);
        end
        cache.(cache_key) = struct('data', mat, 'label_col', label_col);
    end

    entry = cache.(cache_key);
    domain = entry.data(:, [pos_set, entry.label_col]);
end
