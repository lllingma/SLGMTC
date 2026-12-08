function [X, objV] = wshrinkObj_NystromM(x, rho, sX, isWeight, mode, M_struct)
% Tensor singular value shrinkage with implicit Nystrom-induced
% orthogonal transform.

if isWeight == 1
    C = sqrt(sX(3) * sX(2));
end

if ~exist('mode','var')
    mode = 1;
end

X = reshape(x, sX);

if mode == 1
    Y = X2Yi(X, 3);
elseif mode == 3
    Y = shiftdim(X, 1);
else
    Y = X;
end

n3 = size(Y, 3);

% Space domain -> transform domain
Yhat = apply_nystrom_orth_transform(Y, M_struct, 3, true);

objV = 0;

for i = 1:n3
    [uhat, shat, vhat] = svd(full(Yhat(:,:,i)),'econ');

    if isWeight
        weight = C ./ (diag(shat) + eps);
        tau = rho * weight;
        shat = soft(shat, diag(tau));
    else
        shat = max(shat - rho, 0);
    end

    objV = objV + sum(shat(:));
    Yhat(:,:,i) = uhat * shat * vhat';
end

% Transform domain -> space domain
Y = apply_nystrom_orth_transform(Yhat, M_struct, 3, false);

if mode == 1
    X = Yi2X(Y, 3);
elseif mode == 3
    X = shiftdim(Y, 2);
else
    X = Y;
end

end