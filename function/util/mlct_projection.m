function [Z,U]=mlct_projection(X,Y,p,supervised)
%MLCT_PROJECTION Centered PCA or OPLS on the smaller of two Gram matrices.
%   For OPLS, factor the whitened feature-label cross-product instead
%   of forming a second D-by-D matrix. Preserve the generalized eigenvector
%   normalization U'*(Xcentered'*Xcentered + gamma*I)*U = I.
[n,d]=size(X);
k=dimensions(p.dim,n,d,size(Y,2));
k=min([k,d,n-1]);
X=double(X);
mu=full(mean(X,1)); wide=n<d;
if issparse(X)
    if wide
        A=full(X*X'); z=mean(A,1);
        G=bsxfun(@minus,bsxfun(@minus,A,z),z')+mean(z);
    else
        G=full(X'*X)-n*(mu'*mu);
    end
else
    C=bsxfun(@minus,X,mu);
    if wide, G=C*C'; else, G=C'*C; end
end
G=(G+G')/2;
if k<1 || ~any(G(:))
    U=zeros(d,1);
elseif ~supervised
    [U,s]=positive(G,k);
    if wide && ~isempty(s)
        H=bsxfun(@rdivide,U,sqrt(s)');
        U=X'*H-mu'*sum(H,1);
    end
else
    if ~isfield(p,'gamma'), p.gamma=1; end
    validateattributes(p.gamma,{'numeric'},{'scalar','finite','nonnegative','real'});
    g=double(p.gamma);
    if wide
        [V,s]=positive(G,n);
        % V spans the centered sample space. Divide by singular values
        % only after selecting the final directions.
        Y=double(Y);
        F=V'*Y-sum(V,1)'*full(mean(Y,1));
        W=leading(bsxfun(@times,F,sqrt(s./(s+g))),k);
        H=V*bsxfun(@rdivide,W,sqrt(s.*(s+g)));
        U=X'*H-mu'*sum(H,1);
    else
        Y=double(Y);
        F=full(X'*Y)-mu'*full(sum(Y,1));
        G(1:d+1:end)=G(1:d+1:end)+g;
        [R,flag]=chol(G);
        if g>0 && ~flag
            U=R\leading(R'\F,k);
        else
            [V,s]=positive(G,d);
            B=bsxfun(@rdivide,V,sqrt(s)');
            U=B*leading(B'*F,k);
        end
    end
end
% A zero-rank design still needs one zero coordinate for the next stage.
if isempty(U), U=zeros(d,1); end
Z=bsxfun(@minus,X*U,mu*U);
end

function [V,s]=positive(G,k)
n=size(G,1); direct=n<128 || k>=n/3;
if ~direct
    o=struct('v0',sin((1:n)'*sqrt(2)),'tol',1e-10,'maxit',500);
    [V,D,flag]=eigs(G,k,'lm',o);
    direct=flag~=0 || any(~isfinite(diag(D)));
end
if direct, [V,D]=eig(G); end
[s,ix]=sort(diag(D),'descend');
r=min(k,nnz(s>n*eps(max(abs(s)))));
V=V(:,ix(1:r)); s=s(1:r);
end

function U=leading(F,k)
if isempty(F), U=zeros(size(F,1),0); return; end
[U,S,~]=svd(full(F),'econ');
s=diag(S);
U=U(:,1:min(k,nnz(s>max(size(F))*eps(max(s)))));
end

function k=dimensions(value,n,d,L)
% Parse the historical numF*0.5 syntax without executing MATLAB code.
if isstring(value) && isscalar(value), value=char(value); end
if ischar(value)
    v=regexprep(value,'\s','');
    number='(?:\d+(?:\.\d*)?|\.\d+)';
    if ~isempty(regexp(v,['^' number '$'],'once'))
        value=str2double(v);
    else
        % Read the fixed-width name and operator explicitly. Nested regexp
        % tokens do not have consistent capture behavior across engines.
        q=struct('numN',n,'numF',d,'numL',L);
        if numel(v)<4 || ~isfield(q,v(1:4))
            error('MLCT:Dimension','Expected numN, numF or numL.');
        end
        value=q.(v(1:4));
        if numel(v)>4
            if isempty(regexp(v(6:end),['^' number '$'],'once'))
                error('MLCT:Dimension','Expected a numeric factor.');
            end
            factor=str2double(v(6:end));
            switch v(5)
                case '*', value=value*factor;
                case '/', value=value/factor;
                case '+', value=value+factor;
                case '-', value=value-factor;
                otherwise, error('MLCT:Dimension','Unsupported operator.');
            end
        end
    end
    value=ceil(value);
end
validateattributes(value,{'numeric'},{'scalar','integer','positive','finite','real'});
k=double(value);
end
