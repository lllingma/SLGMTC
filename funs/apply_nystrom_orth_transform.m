function Y = apply_nystrom_orth_transform(X, M_struct, dim, transpose_flag)
% Apply implicit transform:
%   M = I - Q*Q' + Q*R*Q'
%
% Fast form:
%   M*Z  = Z + A*(Q'*Z),     A     = Q*(R - I)
%   M'*Z = Z + A_inv*(Q'*Z), A_inv = Q*(R' - I)
%
% transpose_flag = false: apply M
% transpose_flag = true : apply M'

if nargin < 4
    transpose_flag = false;
end

Q = M_struct.Q;

if transpose_flag
    if isfield(M_struct, 'A_inv')
        A = M_struct.A_inv;
    else
        R = M_struct.R';
        A = Q * (R - eye(size(R)));
    end
else
    if isfield(M_struct, 'A')
        A = M_struct.A;
    else
        R = M_struct.R;
        A = Q * (R - eye(size(R)));
    end
end

order = [dim, setdiff(1:ndims(X), dim)];
Xp = permute(X, order);

sz = size(Xp);
Xmat = reshape(Xp, sz(1), []);

QtX = Q' * Xmat;
Ymat = Xmat + A * QtX;

Yp = reshape(Ymat, sz);

[~, inv_order] = sort(order);
Y = permute(Yp, inv_order);
end