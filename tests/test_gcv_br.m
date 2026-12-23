function test_gcv_br()
%TEST_GCV_BR Compare the training-only search with explicit smoothers.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function'),fullfile(root,'function','MLCbase','BR'));
rng(51,'twister');
for n=[123 523]
    X=sparse(double(rand(n,96)<.025));
    X(:,2)=X(:,1); X(1,:)=0;
    A=br_unit_design(X);
    R=chol(full(A'*A)+1.2*eye(97));
    ref=sum((full(A)/R).^2,2);
    for step=[1,31,256]
        h=br_leverage(A,R,step);
        assert(isequal(size(h),[n 1]) && norm(h-ref,inf)<1e-12);
    end
end
X=double(rand(53,15)<.4); X(1,:)=0; X(2,:)=X(3,:);
Y=double(rand(53,6)>.7); Y(:,1)=0; Y(:,2)=1;
m=SetALLParams(struct('name',{{'BalancedBR'}}));
m.param{1}.penaltyScales=[1 .25 .5 2 4 8];
a=MLC_train(sparse(X),sparse(Y),m);
assert(a.linear);
check_search(a,full(br_unit_design(X)),Y);
m.param{1}.maxLinear=0; m.param{1}.maxCenters=17;
[k,d]=KernelBR_fit(X,Y',17,.18,m.param{1});
C=bsxfun(@rdivide,X,max(1,sqrt(sum(X.^2,2))));
D=C(d.centers,:)*C'; K=1+.8*D+.2*D.^2;
R=chol(K(:,d.centers)+1e-8*eye(17),'lower');
check_search(k,(R\K)',Y);
% A selected penalty must reproduce a direct fixed-penalty fit.
p=m.param{1}; p.penaltyScales=[];
b=KernelBR_fit(X,Y',17,k.lambda,p);
[H,S]=KernelBR_predict(k,X,1); [h,s]=KernelBR_predict(b,X,31);
assert(isequal(H,h) && norm(S-s,'fro')<1e-7);
% Zero responses tie on the objective. Use the first scale deterministically.
z=MLC_train(X,zeros(53,2),m);
assert(z.gcv.index==1 && ~any(z.gcv.loss));
for value={[1 1],0,-1,Inf,NaN,ones(2)}
    m.param{1}.penaltyScales=value{1};
    failed=false;
    try
        MLC_train(X,Y,m);
    catch
        failed=true;
    end
    assert(failed);
end
% The held-out targets must not affect the candidate losses, selected
% penalty, scores or predictions, on either map or after method reordering.
for features={sparse(X),X+.01*randn(size(X))}
    te=mod((1:53)',3)==0;
    data=struct('data',features{1},'indices',te,'target',Y');
    o=struct('methods',{{'BalancedBR','GCVBR'}},'storeScores',true,...
        'storePredictions',true,'verbose',false);
    before=rng; oldpath=path;
    [~,~,~,a]=mlc_run(data,o);
    assert(isempty(a.gcv{1}) && strcmp(a.methods{2},'GCVBR'));
    assert(a.penalty(2)==a.gcv{2}.penalties(a.gcv{2}.index));
    o.methods={{'GCVBR'},'BalancedBR'};
    data.target(:,te)=1-data.target(:,te);
    [~,~,~,b]=mlc_run(data,o);
    assert(isequal(a.gcv{2},b.gcv{1}) && isequal(a.penalty,fliplr(b.penalty)));
    assert(isequal(a.predictions{2},b.predictions{1}) && isequaln(a.scores{2},b.scores{1}));
    assert(isequal(before,rng) && strcmp(path,oldpath));
end
fprintf('PASS GCV penalties, effective degrees of freedom, sparse leverage and fold isolation.\n');
end

function check_search(model,F,Y)
g=model.gcv; n=size(F,1);
for i=1:numel(g.penalties)
    A=F'*F+g.penalties(i)*eye(size(F,2));
    H=F*(A\F');
    loss=norm(Y-H*Y,'fro')^2/n/(1-trace(H)/n)^2;
    assert(abs(g.df(i)-trace(H))<1e-8 && abs(g.loss(i)-loss)<1e-8);
end
[~,j]=min(g.loss);
assert(model.lambda==g.penalties(j) && g.index==j);
end

function reset_session(saved,state)
path(saved); rng(state);
end
