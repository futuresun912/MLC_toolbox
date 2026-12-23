function test_auto_gcv()
%TEST_AUTO_GCV Verify score parity, split isolation and decision selection.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
test_rare_precision();
test_decoding();
rng(731,'twister');
m=SetALLParams(struct('name',{{'BalancedBR'}}));
p=m.param{1}; p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
p.joint=br_joint_options(true); p.joint.adaptive=false; p.joint.f1Blend=.25;
p.joint.weights=[2 1 2 4]; p.joint.balanceSupport=true; p.joint.guard=true;
p.joint.auto=true; m.param{1}=p;
legacy=m; legacy.param{1}.joint=rmfield(p.joint,'auto');
X=double(rand(145,12)<.25); Y=double(rand(9,145)<.36);
Y(1,:)=0; Y(2,:)=1; Y(3,16:end)=0;
te=mod((1:size(X,1))',4)==1;
o=struct('storeScores',true,'storePredictions',true,'verbose',false,'seed',31,...
    'methods',{{'GuardGCV','AutoGCV',legacy,m}});
before=rng;
for A={X,sparse(X),X+.01*reshape(sin(1:numel(X)),size(X))}
    d=struct('data',A{1},'target',Y,'indices',te);
    [~,~,v,a]=mlc_run(d,o);
    assert(isequal(a.gcv{1},a.gcv{2}) && isequaln(a.scores{1},a.scores{2}));
    assert(isequal(a.decision{1}.utility,a.decision{2}.utility));
    assert(~isfield(a.decision{1},'strategy'));
    assert(isequaln(v(6:end,1,1),v(6:end,1,2)));
    for k=1:2
        assert(isequal(a.decision{k},a.decision{k+2}));
        assert(isequal(a.predictions{k},a.predictions{k+2}));
    end
    check_strategy(a.decision{2});
    assert(~any(a.predictions{2}(te,1)) && all(a.predictions{2}(te,2)));
    d.target(:,te)=1-d.target(:,te);
    replay=o; replay.methods={'AutoGCV'};
    [~,~,~,b]=mlc_run(d,replay);
    assert(isequal(a.seed,b.seed) && isequal(a.decision{2},b.decision{1}));
    assert(isequaln(a.scores{2},b.scores{1}) && isequal(a.predictions{2},b.predictions{1}));
    assert(isequal(before,rng));
end
% Eleven training rows retain the ordinary BalancedBR calibration.
d=struct('data',X,'target',Y,'indices',(1:size(X,1))'>11);
o.methods={'GuardGCV','AutoGCV'};
[~,~,~,a]=mlc_run(d,o);
assert(all(cellfun(@isempty,a.decision)) && isequaln(a.scores{1},a.scores{2}));
assert(isequal(a.predictions{1},a.predictions{2}));
p.joint.maxContext=0;
for value=[0 1]
    Y=value*ones(3,30); a=fit_joint(Y,Y,p);
    check_strategy(a.decision);
    % Empty truth and prediction get zero for both F1 terms.
    assert(all(abs(a.decision.strategyUtility-(3+6*value)/9)<1e-12));
    assert(strcmp(a.decision.strategy,'guarded') && all(all(br_decisions(a,Y)==Y)));
end
% Repeating the same labels preserves every normalized metric. With
% sets disabled the wide fit streams the grid and rebuilds fold counts.
p.joint.maxSets=0;
Y=double(rand(65,546)<.25); Z=.15*Y+.45*rand(size(Y));
before=rng;
a=fit_joint(Y,Z,p); b=fit_joint(repmat(Y,8,1),repmat(Z,8,1),p);
check_strategy(b.decision);
assert(norm(a.decision.strategyUtility-b.decision.strategyUtility,inf)<1e-12);
assert(strcmp(a.decision.strategy,b.decision.strategy) && isequal(before,rng));
% A fresh mixed-method file must round-trip through the public summary.
file=[tempname '.csv'];
benchmark_adaptive(file,'flags',1,{'F1GCV','SetGCV','GuardGCV','AutoGCV'});
remove=onCleanup(@()delete(file)); %#ok<NASGU>
s=summarize_auto(file);
assert(numel(s)==4 && s(4).folds==5 && strcmp(s(4).method,'AutoGCV'));
assert(all(isfinite([s.microF1])));
fprintf('PASS AutoGCV score parity, split isolation, fallback and streamed selection.\n');
end

function test_rare_precision()
% The first label has one false vote. The second recovers a hit at .20,
% but would fail the marginal precision check if its initial false vote
% were removed before fitting the lower cutoff. The third cannot clear
% its false vote even at .65. The fourth has no calibration votes.
Y=zeros(5,90); Y(1:4,1:10)=1; Y(5,:)=1;
Z=zeros(size(Y)); Z(5,:)=1;
Z(1,11)=.405; Z(2,11)=.41; Z(2,12)=.22; Z(2,1)=.205;
Z(3,12)=.7;
cut=.35*ones(5,1); s=sum(Y,2); c=br_cut_counts([],Z,Y);
H=Z>=cut; h=sum(H & Y,2); v=sum(H,2);
[a,p,q]=br_tail_cuts(cut,c,Z,Y,s,s,20,h,v,true,true);
assert(norm(a-[.41;.20;.35;.35;.35],inf)<1e-12);
assert(isequal(p,sum((Z>=a) & Y,2)) && isequal(q,sum(Z>=a,2)));
% Once the pool has strong evidence, a label with no votes can share
% the pooled margin. This path must agree with the legacy guard.
Z(2,1:10)=.205; c=br_cut_counts([],Z,Y);
b=br_tail_cuts(cut,c,Z,Y,s,s,20,h,v,true,true);
assert(isequal(b,br_tail_cuts(cut,c,Z,Y,s,s,20,h,v,true)));
assert(b(4)<cut(4));
end

function test_decoding()
% Relaxation adds independent positives without changing the top-label
% fallback or the original cost of replacing them by a frequent set.
model=struct('active',true(3,1),'constantOne',false(3,1),'nonempty',true,...
    'threshold',[.6;.5;.5],'relaxedThreshold',[.6;.3;.5]);
S=[.45 .8;.4 .4;.1 .1];
assert(isequal(br_decisions(model,S),logical([1 1;1 1;0 0])));
model.sets=struct('patterns',[1;0;0],'prior',1,'weight',ones(3,1));
model.decision.bonus=.05;
assert(isequal(br_decisions(model,S),logical([1 1;1 0;0 0])));
end

function a=fit_joint(Y,Z,p)
base=struct('active',any(Y,2),'constantOne',all(Y,2),'nonempty',all(any(Y,1)));
a=br_joint_fit(base,Z,Y,p);
end

function check_strategy(d)
u=d.strategyUtility;
assert(isequal(d.strategyNames,{'guarded','under','all'}));
assert(isnumeric(u) && isequal(size(u),[1 3]) && all(u>=0 & u<=1+1e-12));
[~,k]=max(u);
assert(ischar(d.strategy) && strcmp(d.strategy,d.strategyNames{k}));
end

function reset_session(saved,state)
path(saved); rng(state);
end
