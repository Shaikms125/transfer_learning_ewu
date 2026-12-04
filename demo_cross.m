clear;
addpath(genpath('base/classifier/')); addpath(genpath('data/'))
addpath('base/'); addpath(genpath('base/classifier/')); addpath(genpath('data/'))

dim = 30;

% method = @(xs,ys,xt,yt) DAPCA(xs,ys,xt,yt);
% method = @(xs,ys,xt,yt) dapca_1nn(xs,ys,xt,yt,dim);
% method = @(xs,ys,xt,yt) tca_1nn(xs,ys,xt,yt,dim);
method = @(xs,ys,xt,yt) Subspace_Alignment(xs,ys,xt,yt);

within = {'DSADS',2,3; 'DSADS',4,5; 'OPP',2,4; 'OPP',3,5; ...
          'DSADS',2,1; 'PAMAP',1,2; 'OPP',3,1; 'OPP',2,1};
cross  = {'PAMAP','OPP',2,1; 'DSADS','PAMAP',1,2; 'OPP','DSADS',1,1};

res = zeros(11,1);
for t = 1:11
    if t <= 8      % ---- within-dataset: reuse demo.m ----
        file_name = within{t,1}; i0 = within{t,2}; j0 = within{t,3};
        fprintf('Task %d: %s %d->%d\n', t, file_name, i0, j0);
        demo;
    else           % ---- cross-dataset: your existing code ----
        [file_name, file_name2, i, j] = cross{t-8,:};
        fprintf('Task %d: %s(%d) -> %s(%d)\n', t, file_name, i, file_name2, j);
        src_domain = load_data(file_name,i);
        tar_domain = load_data(file_name2,j);
        seq1 = randperm(size(src_domain,1));
        seq2 = randperm(size(tar_domain,1));
        src_domain = src_domain(seq1,:);  tar_domain = tar_domain(seq2,:);
        x_src = zscore(src_domain(:,1:end-1));  y_src = src_domain(:,end);
        x_tar = zscore(tar_domain(:,1:end-1));  y_tar = tar_domain(:,end);
        acc_stl = method(x_src,y_src,x_tar,y_tar);
        fprintf('Acc: %.2f\n',acc_stl);
    end
    res(t) = acc_stl;
end

disp(table((1:11)', res, 'VariableNames', {'Task','Acc'}))

function [src_domain] = load_data(file_name,src_index)
data = []; 
col_sets = {[1:81],[82:162],[163:243],[244:324],[325:405]};
src_set = col_sets{src_index};
%tar_set = col_sets{tar_index};
switch(file_name)
    case 'DSADS'
        load('data/cross_dsads.mat');
        data = data_dsads;
        % index = data(:,end - 1) == 1 | data(:,end - 1) == 2 | data(:,end - 1) == 3 ...
        % | data(:,end - 1) == 4 | data(:,end - 1) == 5 | data(:,end - 1) == 6 ...
        % | data(:,end - 1) == 7 | data(:,end - 1) == 9 | data(:,end - 1) == 12 ...
        % | data(:,end - 1) == 18;
        % % Original filter kept only selected activity IDs.

        index = true(size(data,1),1); %my_change: keep all DSADS rows

        %src_domain = data(index,[src_set,end - 1]);
        %tar_domain = data(index,[tar_set,end - 1]);
        data = data(index,:); %my_change
        src_domain = data(:,[src_set,end]); %my_change
    case 'OPP'
        load('data/cross_opp.mat');
        
        % index = data_opp_loco(:,end) ~= 4;
        % Original filter excluded subject 4 because the last column is the subject ID.
        index = true(size(data_opp,1),1); %my_change: keep all OPP rows and subjects

        data = data_opp(index,:); %my_change

        %data = feature_norm(index,:);
        
        %src_domain = data(:,[src_set,end - 2]);
        %tar_domain = data(:,[tar_set,end - 2]);
        src_domain = data(:,[src_set,end]); %my_change
    case 'PAMAP'
        load('data/cross_pamap.mat');
        data = data_pamap;
        % index = data(:,end - 1) == 1 | data(:,end - 1) == 2 | data(:,end - 1) == 3 ...
        % | data(:,end - 1) == 4 | data(:,end - 1) == 5 | data(:,end - 1) == 6 ...
        % | data(:,end - 1) == 7 | data(:,end - 1) == 9 | data(:,end - 1) == 12 ...
        % | data(:,end - 1) == 13;

        % Original filter kept only selected activity IDs.
        index = true(size(data,1),1); %my_change: keep all PAMAP rows

        %src_domain = data(index,[src_set,end - 1]);
        %tar_domain = data(index,[tar_set,end - 1]);
        pamap_to_common = [4 3 1 2];
        data(:,end) = pamap_to_common(data(:,end)); %my_change
        src_domain = data(:,[src_set,end]); %my_change
end
end

function acc = dapca_1nn(xs, ys, xt, yt, dim)
[~, ~, xs_dapca, xt_dapca] = DAPCA(xs, ys, xt, dim);
[~, acc] = jdknn(xs_dapca, ys, xt_dapca, yt, 1);
end

function acc = tca_1nn(xs, ys, xt, yt, dim)
tca_options.lambda      = 0.1;
tca_options.dim         = dim;
tca_options.kernel_type = 'primal';  % 'primal' | 'linear' | 'rbf'
tca_options.gamma       = 0.1;       % required field in TCA.m even for 'primal'

[xs_tca, xt_tca] = TCA(xs, xt, tca_options);
[~, acc] = jdknn(xs_tca, ys, xt_tca, yt, 1);
end

