function scores = score_lambdas(X, k, anchor, lambdas)
    n = size(X{1},1);
    n_sub = floor(0.8*n);
    if n_sub < anchor
        error('Each 80%% subsample must contain at least %d samples for m=k.', anchor);
    end
    n_runs = 5;
    ids = cell(n_runs,1);
    partitions = cell(n_runs,numel(lambdas));
    for run_id = 1:n_runs
        stream = RandStream('mt19937ar', 'Seed', 2026 + run_id - 1);
        idx = sort(randperm(stream, n, n_sub));
        ids{run_id} = idx(:);
        views = cellfun(@(view) view(idx,:), X, 'UniformOutput', false);
        [features, ~, affinities] = build_anchor(views, anchor, 1, 'rbf');
        transform = build_SLGMTC(features, affinities, k, 'pca');
        for j = 1:numel(lambdas)
            partitions{run_id,j} = SLGMC(features, k, lambdas(j), transform);
        end
    end

    pairs = nchoosek(1:n_runs,2);
    pair_nmi = zeros(size(pairs,1), numel(lambdas));
    for i = 1:size(pairs,1)
        a = pairs(i,1);
        b = pairs(i,2);
        [~, ia, ib] = intersect(ids{a}, ids{b}, 'stable');
        for j = 1:numel(lambdas)
            pair_nmi(i,j) = partition_nmi(partitions{a,j}(ia), partitions{b,j}(ib));
        end
    end
    scores = mean(pair_nmi,1);
end

function score = partition_nmi(labels_a, labels_b)
    % Stability uses MI / sqrt(Ha*Hb) between predictions on shared samples.
    [~,~,a] = unique(labels_a(:));
    [~,~,b] = unique(labels_b(:));
    joint = accumarray([a,b],1) / numel(a);
    pa = sum(joint,2);
    pb = sum(joint,1);
    ha = -sum(pa .* log(pa));
    hb = -sum(pb .* log(pb));
    if ha < eps || hb < eps
        score = 0;
        return
    end
    independent = pa * pb;
    used = joint > 0;
    mi = sum(joint(used) .* log(joint(used) ./ independent(used)));
    score = max(0, min(1, mi / sqrt(ha*hb)));
end
