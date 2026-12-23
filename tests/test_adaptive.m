function test_adaptive()
%TEST_ADAPTIVE Verify score mixing, support-aware calibration and isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
rng(412,'twister');
test_mixture();
test_tail();
X=randn(83,8);
Y=double(rand(6,83)<.3);
Y(2,:)=0; Y(2,1:9)=1; Y(3,:)=0; Y(4,:)=1;
te=mod((1:size(X,1))',3)==1;
dataset=struct('data',X,'target',Y,'indices',te);
m=SetALLParams(struct('name',{{'BalancedBR'}}));
m.param{1}.penaltyScales=[1 .25 .5 2 4 8]; m.param{1}.shrink=.75;
m.param{1}.joint=br_joint_options(true);
o=struct('storeScores',true,'storePredictions',true,'verbose',false,...
    'methods',{{'JointGCV','AdaptiveGCV',m}});
before=rng;
[~,~,~,a]=mlc_run(dataset,o);
assert(isequal(a.gcv{1},a.gcv{2}) && isequal(a.decision{2},a.decision{3}));
assert(isequaln(a.scores{2},a.scores{3}) && isequal(a.predictions{2},a.predictions{3}));
dataset.target(:,te)=1-Y(:,te);
o.methods={'AdaptiveGCV'};
[~,~,~,b]=mlc_run(dataset,o);
assert(isequaln(a.scores{2},b.scores{1}) && isequal(a.predictions{2},b.predictions{1}));
assert(isequal(a.decision{2},b.decision{1}) && isequal(before,rng));
assert(~any(b.predictions{1}(te,3)) && all(b.predictions{1}(te,4)));
% Configurations saved before the new fields were introduced still run.
p=m.param{1}; p.joint=br_joint_options();
q=p; q.joint=rmfield(q.joint,{'tailSupport','adaptive','supportPower'});
assert(isequal(KernelBR_fit(X,Y,22,.18,p),KernelBR_fit(X,Y,22,.18,q)));
for entry={{'tailSupport',-1},{'adaptive',2},{'supportPower',NaN},{'supportPower',3}}
    bad=p; item=entry{1}; bad.joint.(item{1})=item{2};
    failed=false;
    try
        br_joint_sample(bad,40,5);
    catch
        failed=true;
    end
    assert(failed);
end
fprintf('PASS AdaptiveGCV score mixing, rare cutoffs, legacy options and holdout isolation.\n');
end

function test_mixture()
% Fit each omitted residual directly using the same fixed score design.
p=SetBalancedBRParameter([]); p.joint=br_joint_options(true);
p.joint.maxSets=0; p.joint.tailSupport=0;
n=60; Y=double(rand(4,n)<.4); Z=.2+.4*Y+.3*randn(size(Y));
base=struct('active',any(Y,2),'constantOne',all(Y,2),'nonempty',all(any(Y,1)));
a=br_joint_fit(base,Z,Y,p);
F=[ones(1,n);Z;max(0,Z-.2)];
R=p.joint.ridge*eye(size(F,1)); R(1,1)=0;
E=Y-Z; D=zeros(size(E));
for i=1:n
    keep=(1:n)~=i;
    D(:,i)=((E(:,keep)*F(:,keep)')/(F(:,keep)*F(:,keep)'+R))*F(:,i);
end
alpha=min(1,max(0,sum(E(:).*D(:))/sum(D(:).^2)));
assert(abs(a.decision.contextWeight-alpha)<1e-10);
[~,S]=br_decisions(a,Z);
ref=Z+alpha*((E*F')/(F*F'+R))*F;
assert(norm(S-ref,'fro')<1e-9);
% A perfect base score cannot benefit from a correction.
a=br_joint_fit(base,Y,Y,p);
assert(a.decision.contextWeight==0 && ~isfield(a,'context'));
end

function test_tail()
% The first label recovers both positives. The second is rare only in
% the sample, and the third would exceed its allowed vote count.
Y=[1 1 0 0 0 0;1 0 0 0 0 0;1 0 0 0 0 0;1 1 1 1 0 0];
Z=[.31 .21 .08 .07 .06 .04;.21 .04 .03 .03 .01 .02;...
   .21 .24 .28 .04 .03 .01;.9 .8 .7 .6 .1 .05];
cut=[.307;.35;.38;.4];
p=sum(Y,2); total=[2;21;1;30];
a=br_tail_cuts(cut,br_cut_counts([],Z,Y),Z,Y,p,total,20);
assert(a(1)<cut(1) && isequal(a(2:end),cut(2:end)));
% Compare the exact, off-grid prediction counts against a direct oracle.
for run=1:15
    Z=rand(9,68)*.43; Y=double(rand(size(Z))<.18);
    Y(1,:)=0; Y(2,:)=1; p=sum(Y,2); total=p; total(3)=30;
    cut=.24+.3*rand(9,1);
    counts=br_cut_counts([],Z,Y);
    a=br_tail_cuts(cut,counts,Z,Y,p,total,20);
    r=p>0 & total<=20;
    base=bsxfun(@ge,Z,cut); orig=2*nnz(base & Y)/max(1,nnz(base)+nnz(Y));
    best=-1; ref=cut;
    for v=counts.grid
        H=Z(r,:)>=v;
        score=2*nnz(H & Y(r,:))/max(1,nnz(H)+sum(p(r)));
        if score>=best, best=score; floorCut=v; end
    end
    for j=find(r)'
        for v=counts.grid
            if v<floorCut || v>=cut(j), continue; end
            new=Z(j,:)>=v;
            added=new & ~base(j,:);
            tp=nnz(added & Y(j,:));
            if nnz(new)<=p(j) && tp>0 && 2*tp>=orig*nnz(added)
                ref(j)=v;
                break
            end
        end
    end
    assert(isequal(a,ref));
    H=bsxfun(@ge,Z,a);
    assert(2*nnz(H & Y)/max(1,nnz(H)+nnz(Y))>=orig-1e-12);
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
