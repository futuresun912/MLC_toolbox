function [result,negative] = mlknn_counts(X,Y,Q,k,training)
%MLKNN_COUNTS Blocked exact Euclidean neighbors shared by the k-NN models.
%   Prediction returns one sum of training responses per query and label.
%   Training streams leave-one-out counts into positive/negative histograms.
check_array(X,{'real','nonempty','2d'});
[n,d] = size(X);
check_array(Y,{'real','nonempty','2d','nrows',n});
X = double(X); Y = double(Y);
L = size(Y,2);
if training
    m = n;
    result = zeros(L,k+1); negative = result;
else
    check_array(Q,{'real','2d','ncols',d});
    m = size(Q,1);
    if k==n
        result = repmat(full(sum(Y,1)),m,1);
        return
    end
    result = zeros(m,L);
    if m==0 || k==0, return; end
    Q = double(Q);
end
% Distance and response blocks each target at most 2^20 doubles, with a
% minimum of one query. Sparse designs never require a full dense copy.
step = max(1,floor(2^20/max([n,d,L])));
if training && k==n-1
    allCounts = full(sum(Y,1));
else
    % Shift only columns with a large common offset. The first training
    % row is an exact anchor even for very large integer-valued features.
    offset = full(X(1,:));
    span = full(max(X,[],1)-min(X,[],1));
    cols = find(abs(offset)>1e3*span);
    if ~isempty(cols)
        X(:,cols) = bsxfun(@minus,full(X(:,cols)),offset(cols));
        if ~training
            Q(:,cols) = bsxfun(@minus,full(Q(:,cols)),offset(cols));
        end
    end
    normX = full(sum(X.^2,2));
    if training, Q = X; end
    Q = Q';
end
for first=1:step:m
    rows = first:min(first+step-1,m);
    if training && k==n-1
        counts = bsxfun(@minus,allCounts,full(Y(rows,:)));
    else
        B = Q(:,rows);
        dist = bsxfun(@plus,normX,full(sum(B.^2,1))) - 2*full(X*B);
        dist = max(0,dist);
        if training
            dist(rows+n*(0:numel(rows)-1)) = Inf;
        end
        edges = neighbors(dist,k);
        counts = full(edges*Y);
    end
    if training
        % Each (label, number of positive neighbors) pair is a single bin.
        bins = bsxfun(@plus,1:L,L*counts);
        positive = logical(full(Y(rows,:)));
        u = bins(positive); v = bins(~positive);
        result = result+reshape(accumarray(u(:),1,[numel(result),1]),L,k+1);
        negative = negative+reshape(accumarray(v(:),1,[numel(result),1]),L,k+1);
    else
        result(rows,:) = counts;
    end
end
end

function check_array(A,attrs)
% isfinite on a sparse array creates a true entry at every implicit zero.
if issparse(A)
    validateattributes(A,{'numeric','logical'},attrs);
    validateattributes(nonzeros(A),{'numeric','logical'},{'finite'});
else
    validateattributes(A,{'numeric','logical'},[attrs {'finite'}]);
end
end

function edges = neighbors(D,k)
% Rows of the sparse indicator matrix represent queries. Stable selection
% matters when many text documents have the same distance from a query.
[n,m] = size(D);
if k==1
    [~,idx] = min(D,[],1);
elseif exist('mink','builtin') || exist('mink','file')
    [~,idx] = mink(D,k,1);
elseif exist('nth_element','builtin')
    cut = nth_element(D,k,1);
    keep = bsxfun(@lt,D,cut);
    equal = bsxfun(@eq,D,cut);
    need = k-sum(keep,1);
    if any(sum(equal,1)>need)
        equal = equal & bsxfun(@le,cumsum(equal,1),need);
    end
    edges = sparse(double((keep | equal)'));
    return
else
    [~,idx] = sort(D,1,'ascend');
    idx = idx(1:k,:);
end
rows = repmat(1:m,k,1);
edges = sparse(rows(:),idx(:),1,m,n);
end
