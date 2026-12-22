function test_mlknn()
%TEST_MLKNN Recompute neighborhoods, probability tables and scores directly.
root = fileparts(fileparts(mfilename('fullpath')));
old = path;
cleanup = onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'function','MLCbase','MLKNN'), ...
    fullfile(root,'function','MLCbase','BR'),fullfile(root,'function','base','k-nn'));
X = [0 0;0 0;0 1;1 0;0 -1;-1 0;3 0;0 2;3 2];
Y = double([X(:,1)>0 X(:,2)>0 X(:,2)==0 ones(size(X,1),1) zeros(size(X,1),1)]);
Y(1,1) = 1;
T = [0 0;0 .5;0 1;2 2;1 -1];
p = SetMLKNNParameter([]);
method.name = {'MLKNN'};
for k=[1 3 8 12]
    p.numk = k;
    p.type = 1;
    method.param = {p};
    [m,t] = MLKNN_train(X,Y,method);
    [h,u] = MLKNN_test(X,Y,T,m,method);
    [model,s] = reference(X,Y,T,k,p.smooth);
    assert(t>=0 && u>=0 && max(abs(h(:)-s(:)))<1e-12);
    for j=1:4
        assert(isequal(size(m{j}),size(model{j})));
        assert(max(abs(m{j}(:)-model{j}(:)))<1e-12);
    end
    a = MLKNN_train(sparse(X),sparse(Y),method);
    b = MLKNN_test(sparse(X),sparse(Y),sparse(T),a,method);
    assert(isequal(a,m) && isequal(b,h));
    assert(isequal(MLKNN_train(X,2*Y-1,method),m));
    assert(isequal(MLKNN_test(X,Y,T(3,:),m,method),h(3,:)));
    assert(isequal(size(MLKNN_test(X,Y,T([],:),m,method)),[0 size(Y,2)]));
    % Neighbor means also support scalar and continuous responses.
    p.type = 2;
    method.param = {p};
    [model,t] = MLKNN_train(X,Y,method);
    assert(isempty(model) && t>=0);
    expected = sums(X,Y,T,min(k,size(X,1)),false)/min(k,size(X,1));
    [b,t] = MLKNN_test(X,Y,T,model,method);
    assert(isequal(b,expected) && t>=0);
    method.base.name = 'knn'; method.base.param.k = k;
    [b,same,t] = knn_test(sparse(X),Y,sparse(T),[],method);
    assert(isequal(b,expected) && isequal(same,method) && t>=0);
    assert(isequal(knn_test(X,Y(:,1),T,[],method),expected(:,1)));
end
method.name = {'BR'}; method.base.param.k = 3;
m = BR_train(X,Y,method);
assert(isequal(BR_test(X,Y,T,m,method),sums(X,Y,T,3,false)/3));
method.name = {'MLKNN'}; p.type = 1; p.numk = 25; method.param = {p};
m = MLKNN_train(X(1,:),Y(1,:),method);
a = MLKNN_test(X(1,:),Y(1,:),T,m,method);
assert(isequal(a,repmat((Y(1,:)+1)/3,size(T,1),1)));
% Saved older models could have k=n. Test against a supplied lookup table.
legacy = {.25;.75;[.5 .5];[.1 .9]};
a = MLKNN_test(1,1,[1;3],legacy,method);
assert(isequal(size(a),[2 1]) && max(abs(a-.125/(.125+.675)))<1e-12);
p.smooth = 0; method.param = {p};
m = MLKNN_train(X,Y,method);
a = MLKNN_test(X,Y,T,m,method);
assert(all(isfinite(a(:))) && all(a(:,4)==1) && all(a(:,5)==0));
% Force multiple query blocks and verify stable equal-distance decisions.
p.type = 2; p.numk = 3; method.param = {p};
A = (1:1050)'; Q = (1:1020)'+.5;
z = MLKNN_test(A,A,Q,[],method);
assert(isequal(z,[2;(2:1020)']));
z = MLKNN_test(A+1e12,A,Q(1:4)+1e12,[],method);
assert(isequal(z,[2;2;3;4]));
p.numk = 0; method.param = {p};
ok = false;
try
    MLKNN_train(X,Y,method);
catch
    ok = true;
end
assert(ok);
fprintf('PASS blocked ML-kNN, leave-one-out probabilities, tied distances and k-NN means.\n');
end

function [model,s] = reference(X,Y,T,k,smooth)
[n,L] = size(Y);
k = min(k,n-1);
counts = sums(X,Y,X,k,true);
prior = (sum(Y,1)'+smooth)/(n+2*smooth);
pos = zeros(L,k+1); neg = pos;
for j=1:L
    for c=0:k
        pos(j,c+1) = smooth+nnz(counts(:,j)==c & Y(:,j)==1);
        neg(j,c+1) = smooth+nnz(counts(:,j)==c & Y(:,j)==0);
    end
    pos(j,:) = pos(j,:)/sum(pos(j,:));
    neg(j,:) = neg(j,:)/sum(neg(j,:));
end
model = {prior;1-prior;pos;neg};
bins = sums(X,Y,T,k,false)+1;
s = zeros(size(bins));
for i=1:size(T,1)
    for j=1:L
        a = prior(j)*pos(j,bins(i,j));
        b = (1-prior(j))*neg(j,bins(i,j));
        s(i,j) = a/(a+b);
    end
end
end

function counts = sums(X,Y,T,k,loo)
counts = zeros(size(T,1),size(Y,2));
for i=1:size(T,1)
    d = sum(bsxfun(@minus,X,T(i,:)).^2,2);
    if loo, d(i) = Inf; end
    [~,ix] = sort(d);
    counts(i,:) = sum(Y(ix(1:k),:),1);
end
end
