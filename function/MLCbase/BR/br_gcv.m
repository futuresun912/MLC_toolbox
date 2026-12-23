function [lambda,search,bestR,bestW]=br_gcv(G,B,n,positives,base,scales)
%BR_GCV Select a common ridge penalty by generalized cross-validation.
%   G=F'*F and B=F'*Y are shared by every candidate. For 0/1 labels,
%   ||Y||_F^2 is the number of positives. Each small-grid candidate
%   uses a Cholesky factor, without revisiting examples or producing
%   an n-by-n smoother. Equal losses favor the first supplied scale.
%   Optional outputs return the selected upper factor and coefficients
%   to reuse when fitting the final model. Only one candidate is retained.
validateattributes(scales,{'numeric'},{'vector','real','finite','positive','nonempty'});
grid=double(base)*reshape(full(double(scales)),1,[]);
validateattributes(grid,{'double'},{'finite','positive'});
if numel(unique(grid))~=numel(grid)
    error('MLCT:Grid','Use distinct penalty scales.');
end
d=size(G,1);
df=zeros(size(grid)); loss=df; idx=1;
for i=1:numel(grid)
    a=grid(i);
    A=G;
    A(1:d+1:end)=A(1:d+1:end)+a;
    R=chol(A);
    W=R\(R'\B);
    % df = tr(G/(G+aI)). The triangular inverse gives tr(inv(G+aI))
    % as a sum of squares. Coefficients use triangular solves above.
    df(i)=d-a*norm(inv(R),'fro')^2; %#ok<MINV>
    rss=positives-sum(B(:).*W(:))-a*sum(W(:).^2);
    loss(i)=(max(0,rss)/n)/max(eps,1-df(i)/n)^2;
    if i==1 || loss(i)<loss(idx)
        idx=i;
        if nargout>2, bestR=R; bestW=W; end
    end
end
lambda=grid(idx);
search=struct('penalties',grid,'loss',loss,'df',df,'index',idx);
end
