function test_clmlc()
%TEST_CLMLC Verify graph construction, local routing and grouped inference.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
guard=onCleanup(@()reset(saved,state)); %#ok<NASGU>
f=fullfile(root,'function');
addpath(root,f,fullfile(f,'util'),fullfile(f,'util','Spectral_Clustering'),...
    fullfile(f,'FSDR','OPLS'),fullfile(f,'Process','MLCC'),fullfile(f,'Threshold'),...
    fullfile(f,'Clustering','CBMLC'),fullfile(f,'Combination','CLMLC'),...
    fullfile(f,'MLCbase','BR'),fullfile(f,'base','ridge_regression'),...
    fullfile(f,'OutSource','litekmeans'));
rng(824,'twister');
X=randn(62,8); Y=double(rand(62,9)<.38); Y(:,4)=0;
T=randn(7,8);
p=SetMLCCParameter([]);
W=constructSimMat(sparse(X),sparse(Y),p);
assert(isequal(size(W),[9 9]) && nnz(diag(W))==0 && ~any(W(:,4)));
for j=1:9
    for i=1:j-1
        a=Y(:,i)==1; b=Y(:,j)==1; w=0;
        if any(a) && any(b)
            w=(nnz(a & b)/nnz(a | b)+exp(-norm(mean(X(a,:))-mean(X(b,:)))))/2;
        end
        assert(abs(W(i,j)-w)<1e-11 && abs(W(i,j)-W(j,i))<1e-11);
    end
end
% Selecting the smallest eigenvalues separates disconnected components.
W=blkdiag(ones(6)-eye(6),ones(4)-eye(4));
for kind=1:3
    p.SCtype=kind;
    groups=Spectral_Clustering(W,2,p);
    assert(all(groups(1:6)==groups(1)) && all(groups(7:end)==groups(7)) && groups(1)~=groups(7));
end
m=SetALLParams(struct('name',{{'CLMLC','BR'}}));
m.base.name='ridge'; m.base.param.lambda=.4;
m.param{1}.numCls=3; m.param{1}.numMeta=3;
m.param{1}.th=struct('type','SCut','param',linspace(.1,.6,9));
B=MLC_train(X,Y,m);
S=MLC_test(X,Y,T,B,m);
assert(norm(S-reference(X,Y,T,B,m),'fro')<1e-9 && ~any(S(:,4)));
assert(norm(S([4 2],:)-MLC_test(X,Y,T([4 2],:),B,m),'fro')<1e-9);
assert(isequal(size(MLC_test(X,Y,T([],:),B,m)),[0 9]));
% Small, rank-zero and label-free local problems require no clustering.
X=zeros(4,3); Y=[0 1;0 1;0 0;0 0];
m=SetALLParams(struct('name',{{'CLMLC'}})); m.base.name='ridge';
B=MLC_train(X,Y,m);
S=MLC_test(X,Y,zeros(2,3),B,m);
assert(norm(S-[0 2/4.1;0 2/4.1],'fro')<1e-9);
Y(:)=0; B=MLC_train(X,Y,m);
assert(isequal(MLC_test(X,Y,zeros(2,3),B,m),zeros(2,2)));
o=struct('methods',{{{'CLMLC','BR'}}},'verbose',false);
[mu,~,V,info]=mlc_run('flags',o);
assert(size(V,2)==5 && all(isfinite(mu(1:5))) && strcmp(info.methods{1},'CLMLC+BR'));
fprintf('PASS CLMLC label graph, spectral clusters, first-order group fits and held-out rows.\n');
end

function score=reference(X,Y,T,B,m)
% Reconstruct nearest-centroid assignments and solve the augmented
% regressions directly instead of invoking the trained local predictors.
mu=mean(X,1);
A=bsxfun(@minus,X,mu)*B{2}; Q=bsxfun(@minus,T,mu)*B{2};
local=B{1}; score=zeros(size(T,1),size(Y,2));
for q=1:size(T,1)
    [~,c]=min(sum(bsxfun(@minus,local{end},Q(q,:)).^2,2));
    r=local{end-1}==c;
    active=find(any(Y(r,:),1));
    if isempty(active), continue; end
    group=local{c}; order=group{end-1}; ids=group{end};
    for j=1:numel(order)
        cols=active(ids==order(j));
        D=[ones(nnz(r),1) A(r,:)]; H=[1 Q(q,:)];
        if j>1
            prev=active(ids==order(j-1));
            D=[D Y(r,prev)]; H=[H score(q,prev)>m.param{1}.th.param(prev)];
        end
        W=(D'*D+m.base.param.lambda*eye(size(D,2)))\(D'*Y(r,cols));
        score(q,cols)=H*W;
    end
end
end

function reset(saved,state)
path(saved); rng(state);
end
