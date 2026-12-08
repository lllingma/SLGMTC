function [Phi, ind, C_anchor] = build_anchor(X, m, anchor_style, kernel_type, kernel_param)
% BUILD_NYSTROM_PHI_ALL
% X            : cell(1,V) or cell(V,1), each X{v} is N x D_v
% m            : anchor number
% anchor_style : anchor selection strategy
% kernel_type  : 'rbf' | 'linear' | 'poly'
% kernel_param : struct for kernel hyper-parameters
%
% Output:
%   Phi{v} in R^{N x m}, such that K_v \approx Phi{v} * Phi{v}'
%   ind   : shared anchor indices for all views

if nargin < 4 || isempty(kernel_type)
    kernel_type = 'rbf';
end
if nargin < 5 || isempty(kernel_param)
    kernel_param = struct();
end

kernel_type = lower(kernel_type);
V = length(X);
N = size(X{1}, 1);

% 1. concatenate all views for shared anchor selection
XX = [];
for v = 1:V
    XX = [XX, X{v}];
end

% 2. select shared anchor indices
switch anchor_style
    case 1
        [~, ind, ~] = graphgen_anchor(XX, m);
    case 2
        vec = randperm(N);
        ind = vec(1:m);
    case 3
        [~, ~, ~, ~, dis] = litekmeans(XX, m);
        [~, ind] = min(dis, [], 1);
        ind = sort(ind, 'ascend');
    case 4
        [~, ind, ~] = VDA(XX, m);
    otherwise
        error('Unknown anchor_style.');
end
ind = ind(:)';

Phi = cell(1, V);
C_anchor = cell(1, V);
for v = 1:V
    Xv = X{v};
    anchors_v = Xv(ind, :);

    switch kernel_type
        case 'rbf'
            [K_NA, K_AA] = build_rbf_blocks(Xv, anchors_v, kernel_param);
        case 'linear'
            [K_NA, K_AA] = build_linear_blocks(Xv, anchors_v);
        case 'poly'
            [K_NA, K_AA] = build_poly_blocks(Xv, anchors_v, kernel_param);
        otherwise
            error('Unsupported kernel_type: %s', kernel_type);
    end
    C_anchor{v} = K_NA;
    K_AA = (K_AA + K_AA') / 2;
    [U_A, Lam_A] = eig(K_AA);
    lam = real(diag(Lam_A));
    lam(lam < 1e-8) = 1e-8;

    Phi{v} = K_NA * U_A * diag(lam.^(-0.5));
end
end

function [K_NA, K_AA] = build_rbf_blocks(Xv, anchors_v, kernel_param)
dist_NA = EuDist2(Xv, anchors_v, 0);
dist_AA = EuDist2(anchors_v, anchors_v, 0);

if isfield(kernel_param, 'sigma') && ~isempty(kernel_param.sigma)
    sigma_v = kernel_param.sigma;
else
    sigma_v = mean(sqrt(min(dist_NA, [], 2))) * 2;
end
sigma_v = max(sigma_v, 1e-8);

K_NA = exp(-dist_NA / (2 * sigma_v^2));
K_AA = exp(-dist_AA / (2 * sigma_v^2));
end

function [K_NA, K_AA] = build_linear_blocks(Xv, anchors_v)
K_NA = Xv * anchors_v';
K_AA = anchors_v * anchors_v';
end

function [K_NA, K_AA] = build_poly_blocks(Xv, anchors_v, kernel_param)
if isfield(kernel_param, 'degree') && ~isempty(kernel_param.degree)
    degree = kernel_param.degree;
else
    degree = 2;
end

if isfield(kernel_param, 'coef0') && ~isempty(kernel_param.coef0)
    coef0 = kernel_param.coef0;
else
    coef0 = 1;
end

if isfield(kernel_param, 'gamma') && ~isempty(kernel_param.gamma)
    gamma = kernel_param.gamma;
else
    gamma = 1 / max(size(Xv, 2), 1);
end

K_NA = (gamma * (Xv * anchors_v') + coef0) .^ degree;
K_AA = (gamma * (anchors_v * anchors_v') + coef0) .^ degree;
end