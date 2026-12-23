function h=br_leverage(A,R,step,U)
%BR_LEVERAGE Diagonal of A/(R'*R)*A' for row-normalized ridge BR.
%   A is the training design and R the upper Cholesky factor of the
%   regularized Gram. Keep each dense work block within the fit budget.
[n,p]=size(A);
h=zeros(n,1);
% With many sparse rows, applying the same triangular inverse to
% columns of A' costs O(p^3 + p*nnz(A)) instead of O(n*p^2).
% Reuse the factor only when tall enough to amortize its setup.
if issparse(A) && n>=4*p && nnz(A)<.06*numel(A)
    % GCV may already have this inverse from its effective degrees of freedom.
    if nargin<4 || isempty(U), U=inv(R); end %#ok<MINV>
    U=U';
    T=A';
    for first=1:step:n
        q=first:min(n,first+step-1);
        h(q)=sum((U*T(:,q)).^2,1)';
    end
else
    for first=1:step:n
        q=first:min(n,first+step-1);
        h(q)=sum((full(A(q,:))/R).^2,2);
    end
end
end
