function varargout = demo(x_src, y_src, x_tar, y_tar, dim)
% Driver for cross-position / cross-dataset HAR transfer, mirroring demo.py.
%
% To switch methods, edit the single call in run_task() below, then run:
%   demo_cross
%
% Calling demo() with no arguments runs the single standalone task below.

ensure_paths();

if nargin > 0
    varargout{1} = normalize_acc(run_task(x_src, y_src, x_tar, y_tar, dim));
    return;
end

rng(0);
file_name = 'DSADS';         %% 'OPP' | 'DSADS' | 'PAMAP'
dim = 30;                    %% < 81
%% Use i and j to denote the different body positions in each dataset
% 'DSADS', 2, 3;   % RA  -> LA
% 'DSADS', 4, 5;   % RL  -> LL
% 'OPP',   2, 4;   % RUA -> LUA
% 'OPP',   3, 5;   % RLA -> LLA
% 'DSADS', 2, 1;   % RA  -> T
% 'PAMAP', 1, 2;   % H   -> C
% 'OPP',   3, 1;   % RLA -> T
% 'OPP',   2, 1;   % RUA -> T


for i = 2 : 2
    for j = 3 : 3
        if i == j
            continue;
        end
        %% Get source and target domain according to dataset
        [src_domain,tar_domain] = load_data(file_name,i,j);
            n1 = size(src_domain,1);
            n2 = size(tar_domain,1);
            seq1 = randperm(n1);
            seq2 = randperm(n2);
            r_source_domain = src_domain(seq1,:);
            r_target_domain = tar_domain(seq2,:);
            x_src = r_source_domain(:,1:end - 1);
            y_src = r_source_domain(:,end);
            x_tar = r_target_domain(:,1:end - 1);
            y_tar = r_target_domain(:,end);
%
            x_src = zscore(x_src);
            x_tar = zscore(x_tar);

            acc = normalize_acc(run_task(x_src, y_src, x_tar, y_tar, dim));
            fprintf('Acc: %.2f\n', acc);
            if nargout > 0
                varargout{1} = acc;
            end

    end
end
end


function acc = run_task(x_src, y_src, x_tar, y_tar, dim)
% ---- driver: edit this call to switch methods (accuracy in %) --------

    acc = STL(x_src, y_src, x_tar, y_tar, dim) * 100;

    % % TCA + 1NN
    % tca_options = [];
    % tca_options.lambda      = 0.1;
    % tca_options.dim         = dim;
    % tca_options.kernel_type = 'primal'; % 'primal' | 'linear' | 'rbf'
    % tca_options.gamma       = 0.1;      % only used by the 'rbf' kernel
    % [x_src_tca, x_tar_tca] = TCA(x_src, x_tar, tca_options);
    % [~, acc] = jdknn(x_src_tca, y_src, x_tar_tca, y_tar, 1);
    % acc = acc * 100;

    % % DAPCA + Linear SVM
    % [~, ~, x_src_dapca, x_tar_dapca] = DAPCA(x_src, y_src, x_tar, dim);
    % learner = templateSVM('KernelFunction', 'linear', 'Standardize', false);
    % model = fitcecoc(x_src_dapca, y_src, 'Learners', learner);
    % y_pred_dapca = predict(model, x_tar_dapca);
    % acc = mean(y_pred_dapca == y_tar) * 100;

    % % CORAL + 1NN (root CORAL.m)
    % [acc, ~, ~] = CORAL(x_src, y_src, x_tar, y_tar);
    % acc = acc * 100;

    % % CORAL + SVM
    % acc = CORAL_SVM(x_src, y_src, x_tar, y_tar);

    % % GFK + 1NN (requires dim <= 40, i.e. <= 0.5 * n_feature)
    % acc = GFK(x_src, y_src, x_tar, y_tar, dim) * 100;

    % % JCSL
    % acc = JCSL(x_src, y_src, x_tar, y_tar, dim);

    % % DMDAJFR (ignores dim)
    % acc = DMDAJFR(x_src, y_src, x_tar, y_tar, dim) * 100;

    % % Subspace Alignment (ignores dim)
    % acc = Subspace_Alignment(x_src, y_src, x_tar, y_tar);

end


function acc = normalize_acc(acc)
% Convert [0, 1] fractional accuracy to [0, 100] percentage if needed.
    if acc <= 1
        acc = acc * 100;
    end
end


function ensure_paths()
% Put this repo's helper folders at the front of the MATLAB path once.
    persistent configured_root
    root_dir = fileparts(mfilename('fullpath'));
    if strcmp(configured_root, root_dir) && startsWith(which('jdknn'), root_dir)
        return;
    end
    subfolders = { ...
        'base', ...
        fullfile('base', 'classifier'), ...
        fullfile('base', 'preprocess'), ...
        'data', ...
        'DMDAJFR_method', ...
        'DA_SA', ...
        fullfile('libsvm-3.37', 'matlab') ...
    };
    addpath(root_dir, '-begin');
    for k = 1 : numel(subfolders)
        folder = fullfile(root_dir, subfolders{k});
        if isfolder(folder)
            addpath(folder, '-begin');
        end
    end
    configured_root = root_dir;
end


function [src_domain,tar_domain] = load_data(file_name,src_index,tar_index)
    data = []; 
    col_sets = {[1:81],[82:162],[163:243],[244:324],[325:405]};
    src_set = col_sets{src_index};
    tar_set = col_sets{tar_index};
    switch(file_name)
        case 'DSADS'
            load('data/dsads.mat');
            data = data_dsads;
            % index = data(:,end - 1) == 1 | data(:,end - 1) == 2 | data(:,end - 1) == 3 ...
            % | data(:,end - 1) == 4 | data(:,end - 1) == 5 | data(:,end - 1) == 6 ...
            % | data(:,end - 1) == 7 | data(:,end - 1) == 9 | data(:,end - 1) == 12 ...
            % | data(:,end - 1) == 18;
            % Original filter kept only selected activity IDs.

            index = true(size(data,1),1); %my_change: keep all DSADS rows

            src_domain = data(index,[src_set,end - 1]);
            tar_domain = data(index,[tar_set,end - 1]);
        case 'OPP'
            load('data/opp_loco.mat');
            % index = data_opp_loco(:,end) ~= 4;
            % Original filter excluded subject 4 because the last column is the subject ID.
            index = true(size(data_opp_loco,1),1); %my_change: keep all OPP rows and subjects

            %data = feature_norm(index,:);
            data = data_opp_loco(index,:);          % my_change
            src_domain = data(:,[src_set,end - 2]);
            tar_domain = data(:,[tar_set,end - 2]);
        case 'PAMAP'
            load('data/pamap.mat');
            data = data_pamap;
            % index = data(:,end - 1) == 1 | data(:,end - 1) == 2 | data(:,end - 1) == 3 ...
            % | data(:,end - 1) == 4 | data(:,end - 1) == 5 | data(:,end - 1) == 6 ...
            % | data(:,end - 1) == 7 | data(:,end - 1) == 9 | data(:,end - 1) == 12 ...
            % | data(:,end - 1) == 13;

            % Original filter kept only selected activity IDs.
            index = true(size(data,1),1); %my_change: keep all PAMAP rows

            src_domain = data(index,[src_set,end - 1]);
            tar_domain = data(index,[tar_set,end - 1]);
    end
end
