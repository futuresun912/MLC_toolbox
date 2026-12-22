function test_balanced_br()
%TEST_BALANCED_BR Check calibration against direct, leave-one-out refits.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
f=fullfile(root,'function');
addpath(root,f,fullfile(f,'MLCbase','BR'),fullfile(f,'base','ridge_regression'));
rng(513,'twister');
X=double(rand(59,17)>.8); X(3,:)=0; X(:,1)=X(:,2);
Y=double(rand(59,7)>.68); Y(:,1)=0; Y(:,2)=1;
m=SetALLParams(struct('name',{{'BalancedBR'}}));
p=m.param{1}; model=MLC_train(sparse(X),sparse(Y),m);
assert(model.linear);
A=[ones(59,1) bsxfun(@rdivide,X,max(1,sqrt(sum(X.^2,2))))];
R=model.lambda*eye(size(A,2)); z=zeros(size(Y));
for i=1:size(A,1)
    t=(1:size(A,1))~=i;
    z(i,:)=A(i,:)*((A(t,:)'*A(t,:)+R)\(A(t,:)'*Y(t,:)));
end
grid=.05:.01:.65;
tp=zeros(7,numel(grid)); pp=tp;
for j=1:numel(grid)
    H=z>=grid(j); pp(:,j)=sum(H,1)'; tp(:,j)=sum(H & Y,1)';
end
F=sum(tp,1)./max(eps,p.beta^2*nnz(Y)+sum(pp,1));
base=grid(find(F==max(F),1,'last'));
assert(abs(base-model.globalCut)<1e-12);
for j=1:7
    n=nnz(Y(:,j));
    f=tp(j,:)./max(eps,p.beta^2*n+pp(j,:));
    best=grid(find(f==max(f),1,'last'));
    w=p.shrink*n/(n+p.rareCount);
    if ~any(tp(j,:)), w=0; end
    assert(abs(model.threshold(j)-((1-w)*base+w*best))<1e-12);
end
[s,~,h]=MLC_test(X,Y,X,model,m);
ref=A*((A'*A+R)\(A'*Y)); ref(:,2)=1;
assert(norm(s-ref,'fro')<1e-9 && isequal(h,bsxfun(@ge,s,model.threshold')));
assert(~any(h(:,1)) && all(h(:,2)));
m.param{1}.batchSize=3;
[b,~,v]=MLC_test(X,Y,sparse(X),model,m);
assert(norm(s-b,'fro')<1e-10 && isequal(h,v));
assert(isequal(size(MLC_test(X,Y,X([],:),model,m)),[0 7]));
m.param{1}.maxLinear=0; m.param{1}.maxCenters=20;
kernel=MLC_train(X,Y,m);
assert(~kernel.linear && numel(kernel.threshold)==7);
[~,~,v]=MLC_test(X,Y,X,kernel,m); assert(~any(v(:,1)) && all(v(:,2)));
m.param{1}.shrink=0;
globalModel=MLC_train(X,Y,m);
assert(all(globalModel.threshold==globalModel.globalCut));
m=SetALLParams(struct('name',{{'BR'}}));
assert(strcmp(m.base.name,'ridge'));
model=MLC_train(X,Y,m);
assert(isequal(size(MLC_test(X,Y,X(1,:),model,m)),[1 7]));
test_projected();
% Only training labels may influence the fitted decision rule.
for Z={X,X+.01*randn(size(X))}
    t=mod((1:59)',3)==0;
    data=struct('data',Z{1},'indices',t,'target',Y');
    o=struct('methods',{{'BalancedBR'}},'storeScores',true,...
        'storePredictions',true,'verbose',false);
    [~,~,~,a]=mlc_run(data,o);
    data.target(:,t)=1-data.target(:,t);
    [~,~,~,b]=mlc_run(data,o);
    assert(isequal(a.predictions,b.predictions) && isequaln(a.scores,b.scores));
end
fprintf('PASS calibrated binary relevance, projected solve, refitted thresholds and holdout isolation.\n');
end

function reset_session(saved,state)
path(saved); rng(state);
end

function test_projected()
% Compare the preconditioned and whitened paths with an explicit smoother.
X=double(reshape(sin((1:121*38).^2),121,38)>.45);
Y=double(reshape(cos(1:5*121),5,121)>.3);
C=bsxfun(@rdivide,X,sqrt(sum(X,2)));
for lambda=[.18 .005]
    [model,d]=KernelBR_fit(X,Y,31,lambda);
    [~,S]=KernelBR_predict(model,X,13);
    D=C(d.centers,:)*C';
    K=1+.8*D+.2*D.^2;
    R=chol(K(:,d.centers)+1e-8*eye(31),'lower');
    F=R\K; A=F*F'+lambda*eye(31);
    H=F'*(A\F);
    assert(norm(d.leverage-diag(H),inf)<1e-8);
    assert(norm(S-Y*H,'fro')<1e-8);
end
end
