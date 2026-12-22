function W=constructSimMat(X,Y,param)
%CONSTRUCTSIMMAT Construct a training-only instance or label graph.
if ~isfield(param,'sim') || ~isfield(param.sim,'type')
    param.sim.type='Ins-nn';
end
switch lower(param.sim.type)
    case 'clmlc'
        % Original label affinity: mean Jaccard similarity and exp(-d),
        % with Euclidean distance d between positive-example centroids.
        B=double(Y>0); L=size(B,2);
        count=full(sum(B,1));
        cross=full(B'*B);
        union=bsxfun(@plus,count,count')-cross;
        mu=bsxfun(@rdivide,full(B'*double(X)),max(1,count'));
        q=sum(mu.^2,2);
        dist=sqrt(max(0,bsxfun(@plus,q,q')-2*(mu*mu')));
        W=(cross./max(1,union)+exp(-dist))/2;
        W(count==0,:)=0; W(:,count==0)=0;
        W(1:L+1:end)=0;
        W=sparse(W);
        return
    case 'ins-nn'
        A=double(X);
    case {'lab-nn','k-sets'}
        A=double(Y);
    otherwise
        error('MLC:Similarity','Unsupported graph type %s.',param.sim.type);
end
% As in the legacy adjacency routine, store Euclidean distances and
% include an undirected edge if either endpoint selects the other.
n=size(A,1); k=5;
if isfield(param.sim,'k'), k=param.sim.k; end
validateattributes(k,{'numeric'},{'integer','real','finite','positive','scalar'});
k=min(double(k),n-1);
if k<1, W=sparse(n,n); return; end
step=max(1,floor(2^20/n)); norm2=full(sum(A.^2,2));
index=zeros(n,k); distance=index;
for start=1:step:n
    rows=start:min(start+step-1,n);
    D=bsxfun(@plus,norm2(rows),norm2')-2*full(A(rows,:)*A');
    D(sub2ind(size(D),1:numel(rows),rows))=Inf;
    [d,idx]=sort(D,2,'ascend');
    index(rows,:)=idx(:,1:k);
    distance(rows,:)=sqrt(max(0,d(:,1:k)));
end
W=sparse(repmat((1:n)',k,1),index(:),distance(:),n,n);
W=max(W,W');
end
