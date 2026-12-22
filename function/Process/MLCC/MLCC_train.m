function [model,time]=MLCC_train(X,Y,method)
%MLCC_TRAIN Partition labels and fit a random first-order group chain.
%   The two final model cells contain the chain order and label membership.
%   Sun, Kudo and Kimura, A Scalable Clustering-Based Local Multi-Label
%   Classification Method, ECAI 2016, pp. 261-268.
timer=tic;
p=method.param{1}; L=size(Y,2);
k=mlc_cluster_count(p.numCls,L,'numL');
if k==L
    assign=(1:L)';
elseif k==1
    assign=ones(L,1);
else
    switch lower(p.ClsMethod)
        case {'kmeans','litekmeans'}
            A=double(Y');
            assign=litekmeans(A,k,'Start',A(randperm(L,k),:),'MaxIter',20);
        case {'sc','spectral_clustering'}
            if isfield(p,'sim') && strcmpi(p.sim.type,'CLMLC')
                W=constructSimMat(X,Y,p);
            else
                p.sim.type='Ins-nn';
                W=constructSimMat(Y',X,p);
            end
            assign=Spectral_Clustering(W,k,p);
        otherwise
            error('MLC:LabelClusters','Unknown label clustering method.');
    end
    [~,~,assign]=unique(assign(:));
    k=max(assign);
end
order=randperm(k);
model=cell(k+2,1); time=cell(k+1,1);
model{end-1}=order; model{end}=assign;
time{end}=toc(timer);
next=Popmethod(method);
for j=1:k
    A=X;
    if j>1, A=[X Y(:,assign==order(j-1))]; end
    Z=Y(:,assign==order(j));
    [model{j},time{j}]=feval([next.name{1} '_train'],A,Z,next);
end
end
