function [labels,H,primal_res, obj,time_G2 ] = SLGMC(X, c, lambda2, M_temp)
% 去掉视图维张量约束 (G1), 仅保留样本维张量约束 (G2)

% shapes
V = length(X); 
N = size(X{1}, 1);
sX = [N, c, V];

% init 
H = cell(V, 1); 
G2 = cell(V, 1); W2 = cell(V, 1);
[uu, ~, ~] = svds(cell2mat(X), c);
for v = 1:V
    H{v} = uu;
    G2{v} = zeros(N, c); W2{v} = zeros(N, c);
end

rho = 1e-4; max_rho = 1e10; eta_rho = 2;
epson = 1e-7; max_iter = 200;
Isconverg = 0; t = 1; obj = 0;

obj = [];
primal_res = [];
time_G2 = [];

while(Isconverg == 0)
    
    % % 1. update H
    for v = 1:V
        P = X{v}*(X{v}'*H{v}) + (rho*G2{v} + W2{v});
        [uu, ~, vv] = svds(P, c);
        H{v} = uu*vv';
    end    
    % 2. update G2 
    H_tensor = cat(3, H{:});
    h = H_tensor(:);
    
    W2_tensor = cat(3, W2{:});
    w2 = W2_tensor(:);


    t_g2 = tic;
    [G2_tensor, obj_g2] = wshrinkObj_NystromM(h - 1/rho*w2, lambda2/rho, sX, 0, 3, M_temp);
    % [G2_tensor, obj_g2] = wshrinkObj(h - 1/rho*w2, lambda2/rho, sX, 0, 3);
    time_G2(t) = toc(t_g2);

    for v = 1:V
        G2{v} = G2_tensor(:,:,v);
    end


    primal_res(t) = norm(G2_tensor(:) - H_tensor(:), 2) ...
        / max(1, norm(H_tensor(:), 2));
    % 3. update Langrange parameters
    for v = 1:V
        W2{v} = W2{v} + rho*(G2{v} - H{v});
    end
    rho = min(rho*eta_rho, max_rho);

    % compute objective value
    obj1 = 0;
    for v = 1:V
        obj1 = obj1 ...
            - 0.5 * trace((H{v}' * X{v}) * (X{v}' * H{v}));
    end
    obj(t) = obj1 + lambda2 * obj_g2;

    % if convergent
    if t > 1
        rel_obj = abs(obj(t) - obj(t-1)) ...
            / max(1, abs(obj(t-1)));
    else
        rel_obj = inf;
    end

    if (rel_obj < 1e-5 && primal_res(t) < epson) ...
            || t >= max_iter
        Isconverg = 1;
    end

    if t >= max_iter
        Isconverg  = 1;
        fprintf('iter 200\n');
    end
    
    t = t + 1;
    
end

% 输出最终连续特征 H
H = cell2mat(H');
H_norm = H ./ repmat(sqrt(sum(H.^2, 2)), 1, size(H, 2));
rng(5489, 'twister');
labels=litekmeans(H_norm, c, 'MaxIter', 100,'Replicates',10);


end