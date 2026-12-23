function G=br_unit_gram(A)
%BR_UNIT_GRAM Dense feature Gram for row-normalized binary designs.
%   A sparse matrix can have an almost dense Gram. In that regime,
%   multiply bounded dense feature panels by sparse columns, accumulating
%   each inner product in row order. Mirror the opposite triangle.
[n,d]=size(A);
if ~issparse(A) || d<256 || n>32*d || nnz(A)<.03*numel(A)
    G=full(A'*A);
    return
end
G=zeros(d);
step=max(1,min(64,floor(2^20/n)));
for first=1:step:d
    i=first:min(first+step-1,d);
    q=first:d;
    G(i,q)=full(A(:,i)')*A(:,q);
    if first>1, G(i,1:first-1)=G(1:first-1,i)'; end
end
end
