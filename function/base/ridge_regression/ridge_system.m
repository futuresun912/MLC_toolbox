function [W,parent] = ridge_system(X,Y,method,order)
%RIDGE_SYSTEM Solve for every label in one primal or dual factorization.
%   With order, append one predecessor feature per non-root label using
%   the Schur complement. parent(j) is the weight of that predecessor.
lambda=.1;
if isfield(method.base,'param') && isfield(method.base.param,'lambda')
    lambda=method.base.param.lambda;
end
validateattributes(lambda,{'numeric'},{'scalar','real','finite','positive'});
lambda=double(lambda);
[n,d]=size(X); L=size(Y,2); p=d+1;
if size(Y,1)~=n
    error('MLC:RidgeSize','Expected one target row per training example.');
end
check_finite(X);
check_finite(Y);
if n==0 || L==0
    % Under-sampling may leave a label without training examples.
    W=zeros(p,L); parent=zeros(1,L);
    return
end
A=[ones(n,1) double(X)]; Y=double(Y);
if p<=n
    G=full(A'*A);
    G(1:p+1:end)=G(1:p+1:end)+lambda;
    C=full(A'*Y);
    W=G\C;
else
    G=full(A*A');
    G(1:n+1:end)=G(1:n+1:end)+lambda;
    Q=G\full(Y);
    W=A'*Q;
end
if nargin<4, return; end
parent=zeros(1,L);
% All corrections must use the original independent fits. Compute them
% before modifying W. Limit temporary target blocks on large label spaces.
step=max(1,floor(2^20/max(n,p)));
for first=2:step:L
    k=first:min(L,first+step-1);
    a=order(k-1); b=order(k);
    U=Y(:,a);
    if p<=n
        num=sum(U.*Y(:,b),1)-sum(C(:,a).*W(:,b),1);
        den=lambda+sum(U.^2,1)-sum(C(:,a).*W(:,a),1);
    else
        % I-A(A'A+lambda*I)^(-1)A' = lambda*(AA'+lambda*I)^(-1).
        num=sum(U.*Q(:,b),1);
        den=1+sum(U.*Q(:,a),1);
    end
    parent(b)=full(num./den);
end
% Work backwards so no parent has been updated when it is read.
for last=L:-step:2
    k=max(2,last-step+1):last;
    b=order(k);
    W(:,b)=W(:,b)-bsxfun(@times,W(:,order(k-1)),parent(b));
end
end

function check_finite(X)
% Checking all entries of a sparse matrix can materialize its zeros.
if issparse(X), X=nonzeros(X); end
validateattributes(X,{'numeric','logical'},{'2d','real','finite'});
end
