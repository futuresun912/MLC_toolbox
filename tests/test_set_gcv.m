function test_set_gcv()
%TEST_SET_GCV Verify support calibration, score parity and outer split isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
rng(381,'twister');
test_support();
test_counts();
test_guard();
test_margin();
X=double(rand(135,12)<.25);
Y=double(rand(9,135)<.35);
Y(1,:)=0; Y(2,:)=1; Y(3,:)=0; Y(3,1:16)=1;
te=mod((1:size(X,1))',4)==1;
m=SetALLParams(struct('name',{{'BalancedBR'}}));
p=m.param{1}; p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
p.joint=br_joint_options(true); p.joint.adaptive=false; p.joint.f1Blend=.25;
p.joint.weights=[2 1 2 4]; p.joint.balanceSupport=true;
m.param{1}=p;
m.param{1}.joint=rmfield(p.joint,'guard'); % Pre-GuardGCV configuration
guarded=m; guarded.param{1}.joint.guard=true;
before=rng;
for A={sparse(X),X+.01*reshape(sin(1:numel(X)),size(X))}
    d=struct('data',A{1},'target',Y,'indices',te);
    o=struct('storeScores',true,'storePredictions',true,'verbose',false,...
        'methods',{{'F1GCV','SetGCV',m,'GuardGCV',guarded}});
    [~,~,v,a]=mlc_run(d,o);
    assert(isequal(a.gcv{1},a.gcv{2}) && isequaln(a.scores{1},a.scores{2}));
    assert(isequaln(v(6:end,1,1),v(6:end,1,2)));
    assert(isequal(a.decision{2},a.decision{3}) && isequal(a.predictions{2},a.predictions{3}));
    assert(~any(a.predictions{2}(te,1)) && all(a.predictions{2}(te,2)));
    assert(isequal(a.gcv{2},a.gcv{4}) && isequaln(a.scores{2},a.scores{4}));
    assert(isequaln(v(6:end,1,2),v(6:end,1,4)));
    assert(isequal(a.decision{4},a.decision{5}) && isequal(a.predictions{4},a.predictions{5}));
    assert(isequal(a.decision{2}.utility,a.decision{4}.utility));
    assert(~any(a.predictions{4}(te,1)) && all(a.predictions{4}(te,2)));
    b=a.decision{2};
    assert(isempty(intersect(b.loweredLabels,b.raisedLabels)));
    assert(isempty(intersect([1 2 3],union(b.loweredLabels,b.raisedLabels))));
    d.target(:,te)=1-d.target(:,te);
    o.methods={'SetGCV','GuardGCV'};
    [~,~,~,c]=mlc_run(d,o);
    assert(isequal(a.decision{4},c.decision{2}) && isequaln(a.scores{4},c.scores{2}));
    assert(isequal(a.predictions{4},c.predictions{2}));
    assert(isequal(b,c.decision{1}) && isequaln(a.scores{2},c.scores{1}));
    assert(isequal(a.predictions{2},c.predictions{1}) && isequal(before,rng));
end
assert(isempty(br_joint_sample(p,11,9)));
for value={NaN,2,-1,[0 1]}
    for key={'balanceSupport','guard','auto'}
        bad=p; bad.joint.(key{1})=value{1}; failed=false;
        try
            br_joint_sample(bad,135,9);
        catch
            failed=true;
        end
        assert(failed);
    end
end
fprintf('PASS SetGCV and GuardGCV cutoffs, count checks, ranking parity and holdout isolation.\n');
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

function test_margin()
% A rare label shares a cutoff with one stronger peer without admitting
% the calibration negative at .17. A third label exceeds the rarity limit.
Y=zeros(3,25); Y(1:2,1:3)=1; Y(3,1:21)=1;
Z=.01*ones(size(Y)); Z(1,1:3)=.155; Z(2,4)=.175;
s=sum(Y,2); cut=.3*ones(3,1);
c=br_cut_counts([],Z,Y); H=Z>=cut; h=sum(H & Y,2); v=sum(H,2);
[b,t,w]=br_tail_cuts(cut,c,Z,Y,s,s,20,h,v);
[d,p,q]=br_tail_cuts(cut,c,Z,Y,s,s,20,h,v,true);
assert(norm(b-[.15;.30;.30],inf)<1e-12 && norm(d-[.15;.18;.30],inf)<1e-12);
assert(isequal(Z>=b,Z>=d) && isequal(t,p) && isequal(w,q));
end

function test_guard()
% The original .20 proposal adds 4 hits among 30 predictions. At .21
% there are 2 hits among 6. Moving the negatives up removes that option.
Y=ones(5,100); Y(1,41:end)=0; s=sum(Y,2);
Z=Y; Z(1,:)=0;
Z(1,1:2)=.255; Z(1,3:4)=.205; Z(1,41:44)=.255; Z(1,45:66)=.205;
cut=.35*ones(5,1); H=Z>=cut; h=sum(H & Y,2); v=sum(H,2);
c=br_cut_counts([],Z,Y);
a=br_support_cuts(cut,c,100,s,s,20,h,v);
b=br_support_cuts(cut,c,100,s,s,20,h,v,true);
assert(abs(a(1)-.20)<1e-12 && abs(b(1)-.21)<1e-12);
Z(1,45:66)=.255;
c=br_cut_counts([],Z,Y);
assert(isequal(cut,br_support_cuts(cut,c,100,s,s,20,h,v,true)));
% Tolerance is learned from the corrected training scores. Break the
% utility tie in favor of the first bonus to exercise the dictionary.
p=SetBalancedBRParameter([]); p.joint=br_joint_options();
p.joint.maxContext=0; p.joint.bonuses=[1 0]; p.joint.guard=true;
Y=repmat(eye(2),1,30);
base=struct('active',true(2,1),'constantOne',false(2,1),'nonempty',true);
model=br_joint_fit(base,.9*Y,Y,p);
assert(abs(model.decision.countTolerance-.125)<1e-12);
assert(all(abs(model.sets.maxCount-1.125)<1e-12));
% Identical pattern and margin rule. Only the second count is too high.
sets=struct('patterns',[1;0;0],'prior',1,'weight',ones(3,1),'maxCount',1.6);
S=[.7 .7;.48 .6;.41 .55]; H=S>=.45;
[G,~,use]=br_set_decode(S,.45,H,sets,1);
assert(isequal(use,[true false]) && isequal(G,[logical(sets.patterns) H(:,2)]));
pages=br_set_decode(S,.45,H,sets,[1 0]);
assert(isequal(pages(:,:,1),G) && isequal(pages(:,:,2),H));
assert(isequal(G(:,2),br_set_decode(S(:,2),.45,H(:,2),sets,1)));
end

function reset_session(saved,state)
path(saved); rng(state);
end
