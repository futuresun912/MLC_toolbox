function [model,time]=CBMLC_train(X,Y,method)
%CBMLC_TRAIN Cluster training rows and fit one model on each active label set.
%   The last two model cells hold instance assignments and cluster centroids.
%   Nasierding et al., Clustering Based Multi-Label Classification for
%   Image Annotation and Retrieval, SMC 2009. See also Norov-Erdene
%   et al., Locality in Multi-Label Classification Problems, ICPR 2016,
%   and Bhatia et al., Sparse Local Embeddings, NeurIPS 2015.
timer=tic;
p=method.param{1};
if ~isfield(p,'ClsMethod'), p.ClsMethod='litekmeans'; end
n=size(X,1);
k=mlc_cluster_count(p.numCls,n,'numN');
if k==1 || ~any(max(X,[],1)~=min(X,[],1))
    assign=ones(n,1);
else
    switch lower(p.ClsMethod)
        case {'litekmeans','kmeans'}
            if k==n
                assign=(1:n)';
            else
                assign=litekmeans(X,k,'Start',X(randperm(n,k),:),'MaxIter',20);
            end
        case {'sc','spectral_clustering'}
            W=constructSimMat(X,Y,p);
            if size(W,1)~=n, error('MLC:Graph','Expected an instance graph.'); end
            assign=Spectral_Clustering(W,k,p);
        case {'hkmeans','hierarchical_kmeans'}
            % Optional external implementation, with stdout for logging.
            assign=hierKmeansFt(X',10,k,p.mxPts,0,1,1,1);
        otherwise
            error('MLC:Clusters','Unknown instance clustering method.');
    end
end
% Missing cluster IDs must never yield an empty local fit or NaN centroid.
[~,~,assign]=unique(assign(:));
k=max(assign);
members=sparse(1:n,assign,1,n,k);
centroid=bsxfun(@rdivide,full(members'*double(X)),full(sum(members,1))');
model=cell(k+2,1); time=repmat({0},k+1,1);
model{end-1}=assign; model{end}=centroid;
time{end}=toc(timer);
next=Popmethod(method);
for j=1:k
    rows=assign==j; Z=Y(rows,:);
    active=any(Z,1);
    if ~any(active), continue; end
    [model{j},time{j}]=feval([next.name{1} '_train'],X(rows,:),Z(:,active),next);
end
end
