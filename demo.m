% (delete the 'clear;' line)
addpath(genpath('base/classifier/'));
addpath(genpath('data/'))
if ~exist('file_name','var'), file_name = 'DSADS'; i0 = 2; j0 = 3; end  % defaults for standalone runs
dim = 30;

for i = i0 : i0
    for j = j0 : j0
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

            acc_stl = method(x_src,y_src,x_tar,y_tar);
            fprintf('Acc: %.2f\n',acc_stl);

            %dapca
            % [~, ~, x_src_dapca, x_tar_dapca] = DAPCA(x_src, y_src, x_tar, dim);
            % 
            % learner = templateSVM('KernelFunction', 'linear', 'Standardize', false);
            % model = fitcecoc(x_src_dapca, y_src, 'Learners', learner);
            % y_pred_dapca = predict(model, x_tar_dapca);
            % 
            % acc_dapca = mean(y_pred_dapca == y_tar) * 100;
            % fprintf('DAPCA Acc: %.2f\n', acc_dapca);
            %dapca

            % x_src_coral = CORAL(x_src, x_tar);
            % 
            % learner = templateSVM('KernelFunction','linear','Standardize',false);
            % model = fitcecoc(x_src_coral, y_src, 'Learners', learner);
            % 
            % y_pred_coral = predict(model, x_tar);
            % acc_coral = mean(y_pred_coral == y_tar) * 100;
            % 
            % fprintf('CORAL Acc: %.2f\n', acc_coral);

           

    end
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