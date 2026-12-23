function test_toolbox()
%TEST_TOOLBOX No SVM bindings or external datasets are required.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'tests'),fullfile(root,'function','util'));
test_metrics(); test_evaluation_parity(); test_ridge(); test_mlknn(); test_projection();
test_clmlc(); test_balanced_br(); test_gcv_br(); test_joint_br();
test_br_reuse(); test_adaptive(); test_f1_gcv(); test_set_gcv(); test_auto_gcv();
rng(12,'twister'); before=rng; original=path;
[X,Y,fold,kind]=read_Data('flags',5);
check=load(fullfile(root,'dataset','index','5-fold','flags.mat'));
assert(strcmp(kind,'stored') && isequal(check.indices,fold));
[~,~,generated]=read_Data('flags',3,9);
[~,~,again]=read_Data('flags',3,9);
assert(isequal(generated,again) && isequal(size(generated),[194 10]));
assert(isequal(before,rng));
o=struct('methods',{{'BR','KernelBR','rCC','MLKNN','ECC',{'PCA','BR'},{'OPLS','rCC'}}},...
    'trials',[1 2],'storeScores',true,'storePredictions',true,'verbose',false);
[mu,se,v,info]=mlc_run('flags',o);
assert(isequal(size(v),[16 10 7]) && all(isfinite(mu(:))) && all(isfinite(se(:))));
assert(isequal(info.fold,fold(:,1:2)) && isequal(before,rng) && strcmp(path,original));
assert(all(all(info.predictions{1,1}==(info.scores{1,1}>.5))));
o.methods={'rCC','KernelBR'}; o.trials=2; o.metrics='core';
[~,~,a,b]=mlc_run('flags',o);
assert(isequal(b.predictions,info.predictions([3 2],2)));
assert(isequal(a(2:end,:,:),v(2:5,6:10,[3 2])));
% Changing held-out labels cannot change fitted columns, scores or predictions.
d=struct('data',sparse(X),'target',Y,'indices',fold(:,2));
o.trials=1; o.selector=@rank_features; o.featureCount=8;
[~,~,~,first]=mlc_run(d,o);
te=d.indices==1; d.target(:,te)=1-d.target(:,te);
[~,~,~,second]=mlc_run(d,o);
assert(isequal(first.columns{1},second.columns{1}));
for j=1:2
    assert(isequal(first.predictions{j}(te,:),second.predictions{j}(te,:)));
    assert(isequal(first.scores{j}(te,:),second.scores{j}(te,:)));
end
[~,se,~,image]=mlc_run('image',struct('storeScores',true,'verbose',false));
assert(all(isnan(se(:))) && isequal(image.fold,[zeros(400,1);ones(200,1)]));
assert(all(all(isnan(image.scores{1}(1:400,:)))));
% Check all returned legacy trials and folds, including original row order.
[res,s,h]=conductExpriments(struct('name',{{'BR'}}),2,5,'flags');
for r=1:2
    for k=1:5
        te=fold(:,r)==k;
        assert(isequal(s{r}{k},info.scores{1,r}(te,:)));
        assert(isequal(h{r}{k},double(info.predictions{1,r}(te,:))));
        assert(res{r}{k}.exact==v(2,(r-1)*5+k,1));
    end
end
% A logical mask denotes a held-out subset, including when stored sparsely.
fixed=struct('data',sparse(X),'target',Y,'indices',fold(:,1)==1);
runopts=struct('methods',{{'BR'}},'verbose',false,'storeScores',true);
[~,~,u,logicalSplit]=mlc_run(fixed,runopts);
assert(strcmp(logicalSplit.source,'fixed') && isequal(logicalSplit.fold,double(fixed.indices)));
assert(norm(logicalSplit.scores{1}(fixed.indices,:)-info.scores{1}(fixed.indices,:),'fro')<1e-9);
fixed.indices=sparse(double(fixed.indices));
[~,~,w]=mlc_run(fixed,runopts);
assert(isequaln(u(2:end),w(2:end)));
% Signed labels are equivalent to binary labels. Do not silently map
% intermediate zeros in signed data (e.g. missing values) to negatives.
fixed.target=2*Y-1;
[~,~,signed]=mlc_run(fixed,runopts);
assert(isequaln(signed(2:end),w(2:end)));
fixed.target(1,1)=0;
reject(@()mlc_run(fixed,runopts));
fixed.target=Y;
fixed.data(1,1)=NaN; reject(@()mlc_run(fixed,runopts));
for item={{'BR','KernelBR'},{'PCA','MLKNN','BR'},{'ECC','rCC','BR'}}
    runopts.methods={item{1}};
    reject(@()mlc_run('flags',runopts));
end
% Replay supplied IDs and reject conflicting or invalid split choices.
replay=struct('methods',{{'BR'}},'verbose',false,'foldId',fold(:,1:2),'trials',[1 2]);
[~,~,u,x]=mlc_run('flags',replay);
assert(isequal(u(2:end,:),v(2:end,:,1)) && strcmp(x.source,'supplied'));
assert(isequal(size(x.evalSeconds),[10 1]) && all(x.evalSeconds>=0));
replay.splitSeed=1; reject(@()mlc_run('flags',replay));
reject(@()mlc_run('image',struct('foldId',flipud(image.fold))));
reject(@()mlc_run(d,struct('foldId',d.indices)));
reject(@()mlc_run('flags',struct('foldId',ones(194,1))));
reject(@()mlc_run('flags',struct('methods',{{{'BalancedBR','rCC'}}})));
invalid=o; invalid.selector=@(A,B)ones(1,size(A,2));
reject(@()mlc_run(d,invalid));
reject(@()read_Data('image',5,1));
reject(@()mlc_run('flags',struct('trials',11)));
reject(@()mlc_run('flags',struct('methods',{{'undefined_method'}})));
d.indices(2)=9; reject(@()mlc_run(d,o));
assert(isequal(before,rng) && strcmp(path,original));
test_kernel(root);
fprintf('PASS stored, supplied, generated and fixed splits, nested models and legacy cells.\n');
end

function test_kernel(root)
addpath(fullfile(root,'function','MLCbase','BR'));
X=randn(37,9); Y=rand(5,37)>.6; Y(1,:)=0; Y(2,:)=1;
[m,d]=KernelBR_fit(X,Y,19);
[H,S]=KernelBR_predict(m,X);
[h,s]=KernelBR_predict(m,X,4);
assert(isequal(H,h) && norm(S-s,'fro')<1e-9 && ~any(H(1,:)) && all(H(2,:)));
assert(numel(d.centers)==19 && all(d.leverage>=0 & d.leverage<1));
assert(d.threshold==max(d.thresholds(d.looMicro==max(d.looMicro))));
assert(isequal(size(KernelBR_predict(m,X([],:))),[5 0]));
% Dropping the sole feature yields an intercept-only map. The fit must
% ignore changes to the constant column, even for inexact decimals.
for c=[2 .1]
    x=c*ones(12,1); y=mod(1:12,2);
    m=KernelBR_fit(x,y);
    [h,s]=KernelBR_predict(m,[c;2*c;-c],1);
    assert(isempty(m.columns) && all(isfinite(s)) && all(s==s(1)) && all(h==h(1)));
    m=KernelBR_fit(x(1),y(1));
    assert(KernelBR_predict(m,-c)==y(1));
end
end

function order=rank_features(A,B)
[~,order]=sort(full(sum(abs(B'*A),1)),'descend');
end

function reject(fn)
try
    fn();
catch
    return
end
error('MLCT:Test','Expected invalid inputs to fail.');
end

function reset_session(saved,state)
path(saved); rng(state);
end
