function [lambda,search,bestR,bestW,bestInv]=br_gcv(G,B,n,positives,base,scales,useLower)
%BR_GCV Select a common ridge penalty by generalized cross-validation.
%   G=F'*F and B=F'*Y are shared by every candidate. For 0/1 labels,
%   ||Y||_F^2 is the number of positives. Each small-grid candidate
%   uses a Cholesky factor, without revisiting examples or producing
%   an n-by-n smoother. Equal losses favor the first supplied scale.
%   Return the winning Cholesky factor and coefficients for the final
%   fit. KernelBR uses a lower factor, linear BR an upper factor. The
%   optional fifth output reuses the triangular inverse for leverage.
if nargin<7, useLower=false; end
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
    if useLower
        R=chol(A,'lower');
        W=R'\(R\B);
    else
        R=chol(A);
        W=R\(R'\B);
    end
    % df = tr(G/(G+aI)). The triangular inverse gives tr(inv(G+aI))
    % as a sum of squares. Coefficients use triangular solves above.
    U=inv(R); %#ok<MINV>
    df(i)=d-a*norm(U,'fro')^2;
    rss=positives-sum(B(:).*W(:))-a*sum(W(:).^2);
    loss(i)=(max(0,rss)/n)/max(eps,1-df(i)/n)^2;
    if i==1 || loss(i)<loss(idx)
        idx=i;
        if nargout>2, bestR=R; bestW=W; end
        if nargout>4, bestInv=U; end
    end
    clear U
end
lambda=grid(idx);
search=struct('penalties',grid,'loss',loss,'df',df,'index',idx);
end
