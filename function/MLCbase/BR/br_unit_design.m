function A=br_unit_design(X)
%BR_UNIT_DESIGN Normalize each row and append a regularized intercept.
n=size(X,1);
if ~issparse(X) && nnz(X)<.12*numel(X), X=sparse(double(X)); end
X=double(X);
s=sqrt(full(sum(X.^2,2)));
s(s==0)=1;
if issparse(X)
    A=[sparse(ones(n,1)) spdiags(1./s,0,n,n)*X];
else
    A=[ones(n,1) bsxfun(@rdivide,X,s)];
end
end
