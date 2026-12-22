function assign=Spectral_Clustering(W,k,param)
%SPECTRAL_CLUSTERING Cluster the lowest Laplacian eigenvectors.
%   SCtype 1 is unnormalized, 2 random walk, 3 symmetric normalized.
%   Reference: von Luxburg, A Tutorial on Spectral Clustering (2007).
n=size(W,1);
if size(W,2)~=n, error('MLC:Graph','Expected a square adjacency matrix.'); end
validateattributes(k,{'numeric'},{'real','integer','positive','finite','scalar'});
k=min(double(k),n);
if k==n, assign=(1:n)'; return; end
if k==1, assign=ones(n,1); return; end
if nnz(W)==0, assign=mod((0:n-1)',k)+1; return; end
kind=1;
if nargin>2 && isfield(param,'SCtype'), kind=param.SCtype; end
W=(W+W')/2;
degree=full(sum(W,2));
L=spdiags(degree,0,n,n)-W;
if kind==2 || kind==3
    degree(degree==0)=1;
    D=spdiags(1./sqrt(degree),0,n,n);
    L=D*L*D;
end
L=(L+L')/2;
direct=n<=192 || k>=n/2;
if ~direct
    % Shift the spectrum so largest magnitudes correspond to the smallest
    % eigenvalues of L, avoiding shift-invert on a singular Laplacian.
    shift=2*full(max(diag(L)));
    opts=struct('v0',cos((1:n)'*sqrt(2)),'tol',1e-8,'maxit',300);
    [U,~,flag]=eigs(shift*speye(n)-L,k,'lm',opts);
    if flag && n>2048, error('MLC:Graph','The spectral embedding did not converge.'); end
    direct=flag~=0;
end
if direct
    [U,S]=eig(full(L));
    [~,ix]=sort(diag(S),'ascend');
    U=U(:,ix(1:k));
end
if kind==2, U=D*U; end
assign=litekmeans(U,k,'Start',U(randperm(n,k),:));
end
