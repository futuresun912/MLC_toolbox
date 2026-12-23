function test_set_gcv()
%TEST_SET_GCV Verify support calibration, score parity and outer split isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
rng(381,'twister');
test_support();
test_counts();
X=double(rand(135,12)<.25);
Y=double(rand(9,135)<.35);
Y(1,:)=0; Y(2,:)=1; Y(3,:)=0; Y(3,1:16)=1;
te=mod((1:size(X,1))',4)==1;
m=SetALLParams(struct('name',{{'BalancedBR'}}));
p=m.param{1}; p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
p.joint=br_joint_options(true); p.joint.adaptive=false; p.joint.f1Blend=.25;
p.joint.weights=[2 1 2 4]; p.joint.balanceSupport=true;
m.param{1}=p;
before=rng;
for A={sparse(X),X+.01*reshape(sin(1:numel(X)),size(X))}
    d=struct('data',A{1},'target',Y,'indices',te);
    o=struct('storeScores',true,'storePredictions',true,'verbose',false,...
        'methods',{{'F1GCV','SetGCV',m}});
    [~,~,v,a]=mlc_run(d,o);
    assert(isequal(a.gcv{1},a.gcv{2}) && isequaln(a.scores{1},a.scores{2}));
    assert(isequaln(v(6:end,1,1),v(6:end,1,2)));
    assert(isequal(a.decision{2},a.decision{3}) && isequal(a.predictions{2},a.predictions{3}));
    assert(~any(a.predictions{2}(te,1)) && all(a.predictions{2}(te,2)));
    b=a.decision{2};
    assert(isempty(intersect(b.loweredLabels,b.raisedLabels)));
    assert(isempty(intersect([1 2 3],union(b.loweredLabels,b.raisedLabels))));
    d.target(:,te)=1-d.target(:,te);
    o.methods={'SetGCV'};
    [~,~,~,c]=mlc_run(d,o);
    assert(isequal(b,c.decision{1}) && isequaln(a.scores{2},c.scores{1}));
    assert(isequal(a.predictions{2},c.predictions{1}) && isequal(before,rng));
end
assert(isempty(br_joint_sample(p,11,9)));
for value={NaN,2,-1,[0 1]}
    p.joint.balanceSupport=value{1}; failed=false;
    try
        br_joint_sample(p,135,9);
    catch
        failed=true;
    end
    assert(failed);
end
fprintf('PASS SetGCV support cutoffs, count reuse, ranking parity and holdout isolation.\n');
end

function test_support()
% Tied scores, a harmful raise, a floor with no hits, and a label with
% only 20 sampled positives but 21 in the complete training partition.
Y=zeros(8,80); Y(1:2,1:24)=1; Y(3,1:20)=1; Y(5,:)=1;
Y(6:7,1:24)=1; Y(8,1:20)=1;
Z=zeros(size(Y)); Z([1 3 8],1:18)=.205; Z(1,1:3)=.55;
Z(2,1:24)=.6; Z(2,25:48)=.38; Z(5,:)=1;
Z(6,1:24)=.38; Z(6,25:48)=.6; Z(7,25:48)=.2;
s=sum(Y,2); total=s; total(8)=21;
cut=.35*ones(size(s)); H=bsxfun(@ge,Z,cut);
a=br_support_cuts(cut,br_cut_counts([],Z,Y),80,s,total,20,sum(H & Y,2),sum(H,2));
assert(norm(a-[.20;.42;.35;.35;.35;.35;.35;.20],inf)<1e-12);
% A single label also exercises the row-vector histogram case.
z=Z(2,:); y=Y(2,:);
b=br_support_cuts(.35,br_cut_counts([],z,y),80,24,24,20,24,48);
assert(abs(b-.42)<1e-12);
end

function test_counts()
for i=1:10
    Y=double(rand(15,120)<.3); Y(1:5,21:end)=0;
    Z=.2*Y+.45*rand(size(Y)); s=sum(Y,2);
    cut=.2+.25*rand(size(s)); counts=br_cut_counts([],Z,Y);
    [cut,h,v]=br_f1_cuts(cut,counts,Z,Y,s,s,20,.25,20);
    H=bsxfun(@ge,Z,cut);
    assert(isequal(h,sum(H & Y,2)) && isequal(v,sum(H,2)));
    ref=br_tail_cuts(cut,counts,Z,Y,s,s,20);
    [cut,h,v]=br_tail_cuts(cut,counts,Z,Y,s,s,20,h,v);
    H=bsxfun(@ge,Z,cut);
    assert(isequal(cut,ref) && isequal(h,sum(H & Y,2)) && isequal(v,sum(H,2)));
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
