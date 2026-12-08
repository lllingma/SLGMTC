clear;
project_dir = fileparts(mfilename('fullpath'));
addpath(project_dir, fullfile(project_dir, 'funs'));

% Set dataname to the name of a multi-view MAT file on the MATLAB path.
dataname = 'HW';
datafull = load([dataname, '.mat']);
label_fields = intersect(fieldnames(datafull), {'Y','y','labels','label','truelabel','gnd','gt'});
Y = datafull.(label_fields{1});
if iscell(Y), Y = Y{1}; end
if min(Y(:)) < 1, Y = Y + 1; end
Y = Y(:);

view_fields = intersect(fieldnames(datafull), {'X','data','fea'});
X = datafull.(view_fields{1});
if size(X,1) ~= 1, X = X'; end
n = numel(Y);
k = numel(unique(Y));  % Known number of clusters for this benchmark.
anchor = 6*k;
lambda_grid = 10.^(-4:0);

order_stream = RandStream('mt19937ar', 'Seed', 0);
order = randperm(order_stream, n);
Y = Y(order);
for v = 1:numel(X)
    if size(X{v},2) == n, X{v} = X{v}'; end
    X{v} = NormalizeData(X{v}(order,:));
end
clear datafull
fprintf('Dataset: %s | Samples: %d | Views: %d | Clusters: %d | Anchors: %d\n', ...
    dataname, n, numel(X), k, anchor);

stability_scores = score_lambdas(X, k, anchor, lambda_grid);
[best_stability, best_index] = max(stability_scores);
lambda2 = lambda_grid(best_index);  % The first (smallest) lambda wins a tie.
fprintf('Lambda\tMean pairwise stability NMI\n');
fprintf('%.0e\t%.8f\n', [lambda_grid; stability_scores]);

% Fit once on all samples at the selected lambda, then evaluate against Y.
[Phi, ind, C_anchor] = build_anchor(X, anchor, 1, 'rbf');
M_temp = build_SLGMTC(Phi, C_anchor, k, 'pca');
[labels, H, primal_res, obj, time_g2] = SLGMC(Phi, k, lambda2, M_temp);
results = EvaluationMetrics(Y, labels);


