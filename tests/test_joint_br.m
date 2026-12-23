function test_joint_br()
%TEST_JOINT_BR Verify conditional leave-one-out, set search and split isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function'),fullfile(root,'function','MLCbase','BR'),...
    fullfile(root,'function','Threshold'),fullfile(root,'eval'));
rng(17,'twister');
m=SetALLParams(struct('name',{{'BalancedBR'}}));
m.param{1}.joint=br_joint_options();
test_residual(m.param{1});
test_sets(m.param{1});
test_grids(m.param{1});
X=double(rand(64,13)>.72); X(3,:)=0; X(2,:)=X(1,:);
Y=double(rand(64,7)>.65); Y(:,1)=0; Y(:,2)=1; Y(:,7)=Y(:,3);
before=rng;
for A={sparse(X),X+.01*reshape(sin(1:numel(X)),size(X))}
    m.param{1}.maxCenters=16; m.param{1}.batchSize=64;
    a=MLC_train(A{1},sparse(Y),m);
    assert(isequal(before,rng) && a.linear==issparse(A{1}));
    [S,~,H]=MLC_test([],[],A{1},a,m);
    m.param{1}.batchSize=1;
    [s,~,h]=MLC_test([],[],A{1},a,m);
    assert(norm(S-s,'fro')<1e-8 && isequal(H,h));
    assert(~any(H(:,1)) && all(H(:,2)) && ~any(S(:,1)) && all(S(:,2)==1));
    assert(isequal(size(MLC_test([],[],A{1}([],:),a,m)),[0 7]));
    override=m; override.th=struct('type','SCut','param',.3);
    [s,~,h]=MLC_test([],[],A{1},a,override);
    assert(isequal(h,s>.3));
    te=mod((1:size(Y,1))',4)==1;
    d=struct('data',A{1},'target',Y','indices',te);
    opts=struct('methods',{{'JointBR','BalancedBR'}},'storePredictions',true,...
        'storeScores',true,'verbose',false);
    [~,~,~,first]=mlc_run(d,opts);
    assert(isequal(size(first.decision{1}.utility),[3 4]) && isempty(first.decision{2}));
    d.target(:,te)=1-d.target(:,te);
    opts.methods={'BalancedBR',{'JointBR'}};
    [~,~,~,second]=mlc_run(d,opts);
    assert(isequaln(first.scores{1},second.scores{2}));
    assert(isequal(first.predictions{1},second.predictions{2}));
    assert(isequal(first.decision{1},second.decision{2}) && isequal(before,rng));
    % The combined preset shares the GCV fit and uses the joint decision grid.
    custom=SetALLParams(struct('name',{{'BalancedBR'}}));
    custom.param{1}.joint=br_joint_options();
    custom.param{1}.penaltyScales=[1 .25 .5 2 4 8];
    custom.param{1}.shrink=.75;
    opts.methods={'GCVBR','JointGCV',custom};
    [~,~,~,third]=mlc_run(d,opts);
    assert(isequal(third.gcv{1},third.gcv{2}) && isempty(third.decision{1}));
    assert(isequal(third.decision{2},third.decision{3}));
    assert(all(all(isfinite(third.scores{2}(te,:)))));
    assert(isequaln(third.scores{2},third.scores{3}) && isequal(third.predictions{2},third.predictions{3}));
end
% Turning off both context and set priors with one fixed beta recovers BR calibration.
base=SetALLParams(struct('name',{{'BalancedBR'}}));
ref=MLC_train(X,Y,base);
off=m; off.param{1}.joint.maxContext=0; off.param{1}.joint.maxSets=0;
off.param{1}.joint.betas=.85;
a=MLC_train(X,Y,off);
assert(~isfield(a,'context') && isequal(ref.threshold,a.threshold));
tiny=MLC_train(X(1:9,:),Y(1:9,:),m);
assert(~isfield(tiny,'decision'));
for v={zeros(64,1),ones(64,1),Y(:,3)}
    a=MLC_train(X,v{1},m);
    [s,~,h]=MLC_test([],[],X,a,m);
    assert(all(isfinite(s(:))) && isequal(size(h),[64 1]));
    if all(v{1}==v{1}(1)), assert(isequal(h,v{1})); end
end
[rows,~]=br_joint_sample(m.param{1},20000,2);
assert(numel(rows)==16384 && numel(unique(rows))==16384 && isequal(before,rng));
for item={{'weights',[0 0 0 0]},{'ridge',0},{'bonuses',[.5 1]},...
          {'betas',NaN},{'maxSets',-1},{'maxContext',.5}}
    bad=m; key=item{1}; bad.param{1}.joint.(key{1})=key{2};
    failed=false;
    try
        MLC_train(X,Y,bad);
    catch
        failed=true;
    end
    assert(failed);
end
fprintf('PASS JointBR residual refits, objectives, set decisions, batching and split isolation.\n');
end

function test_residual(p)
% Directly refit residuals with the current row removed, keeping Z fixed.
n=36; Z=rand(5,n)*.9-.2;
Y=double(rand(5,n)>.6);
p.joint.maxSets=0; p.joint.betas=p.beta;
a=br_joint_fit(flags(Y),Z,Y,p);
C=a.context; F=Z(C.columns,:);
F=[ones(1,n);F;max(0,F-.2)];
R=p.joint.ridge*eye(size(F,1)); R(1,1)=0;
E=Y-Z; ref=Z;
for i=1:n
    k=(1:n)~=i;
    W=(E(:,k)*F(:,k)')/(F(:,k)*F(:,k)'+R);
    ref(:,i)=ref(:,i)+W*F(:,i);
end
cut=br_fit_cuts(br_cut_counts([],ref,Y),sum(Y,2),p);
assert(norm(cut-a.threshold,inf)<1e-12);
W=(E*F')/(F*F'+R);
[~,S]=br_decisions(a,Z);
assert(norm(S-Z-W*F,'fro')<1e-10);
end

function test_sets(p)
% Check every objective against explicit rows, including a packed-word boundary.
Y=zeros(34,45); Y(1,1:15)=1; Y(32,16:30)=1; Y(33,31:45)=1;
Y(34,1:2:end)=1;
Z=.1+.05*randn(size(Y))+.15*Y;
Z(~any(Y,2),:)=0;
p.joint.maxContext=0; p.joint.weights=[1 2 3 4];
a=br_joint_fit(flags(Y),Z,Y,p);
d=a.decision;
ref=zeros(size(d.utility));
for fold=1:3
    v=fold:3:size(Y,2); k=setdiff(1:size(Y,2),v);
    truth=Y(:,k); z=Z(:,k); s=sum(truth,2);
    [patterns,~,group]=unique(truth','rows');
    freq=accumarray(group,1);
    [freq,order]=sort(freq,'descend'); order=order(freq>=2);
    patterns=patterns(order,:)'; freq=freq(freq>=2);
    for b=1:numel(d.betas)
        p.beta=d.betas(b);
        layer=flags(truth);
        layer.threshold=br_fit_cuts(br_cut_counts([],z,truth),s,p);
        [H,S]=br_decisions(layer,Z(:,v));
        for j=1:numel(d.bonuses)
            P=H;
            for i=1:numel(v)
                margin=(S(:,i)-layer.threshold).*max(1,(mean(s)+1)./(s+1));
                best=sum(max(margin,0));
                for r=1:numel(freq)
                    value=patterns(:,r)'*margin+d.bonuses(j)*sqrt(freq(r)/numel(k));
                    if value>best, best=value; P(:,i)=patterns(:,r); end
                end
            end
            metrics=Evaluation(Y(:,v)',[],P','core');
            q=[metrics.exact metrics.hamming metrics.macroF1 metrics.microF1];
            ref(b,j)=ref(b,j)+(q*p.joint.weights')/sum(p.joint.weights)/3;
        end
    end
end
assert(max(abs(ref(:)-d.utility(:)))<1e-12);
assert(d.utility(d.betas==d.beta,d.bonuses==d.bonus)==max(d.utility(:)));
% Equal utility keeps the independent prediction. A large margin permits
% a previously unseen set, even when a pattern dictionary is available.
sets=struct('weight',[1;1],'patterns',[1;0],'prior',.5);
S=[.375 .75 .9;.625 .6 .9]; H=S>=.5;
out=br_set_decode(S,[.5;.5],H,sets,.5);
assert(isequal(out,logical([0 1 1;1 0 1])));
end

function test_grids(p)
% Duplicated bonuses force the same decisions through the streaming path.
Y=zeros(65,600);
Y(1,1:4:end)=1; Y(32,2:4:end)=1; Y(33,3:4:end)=1; Y(65,4:4:end)=1;
Y(4,1:5:end)=1;
Z=.13*Y+.23+.11*reshape(sin(1:numel(Y)),size(Y));
p.joint.maxContext=0; p.joint.betas=[.25 1 2];
a=br_joint_fit(flags(Y),Z,Y,p);
p.joint.bonuses=repmat(p.joint.bonuses,1,3);
p.joint.betas=sparse(p.joint.betas);
b=br_joint_fit(flags(Y),Z,Y,p);
assert(isequal(b.decision.utility,repmat(a.decision.utility,1,3)));
assert(isequal(b.threshold,a.threshold) && b.decision.bonus==a.decision.bonus);
% Unique patterns cannot become frequent in any training fold.
Y=eye(20);
p.joint=br_joint_options(); p.joint.maxContext=0;
a=br_joint_fit(flags(Y),.6*Y,Y,p);
assert(~isfield(a,'sets') && ~any(any(diff(a.decision.utility,1,2))));
end

function a=flags(Y)
a=struct('active',any(Y,2),'constantOne',all(Y,2),'nonempty',all(any(Y,1)));
end

function reset_session(saved,state)
path(saved); rng(state);
end
