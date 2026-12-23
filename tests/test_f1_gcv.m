function test_f1_gcv()
%TEST_F1_GCV Check cutoff evidence, ranking parity and split isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
rng(4127,'twister');
test_cuts();
test_bonus_pages();
X=double(rand(122,13)<.2);
Y=double(rand(8,122)<.4);
Y(1,:)=0; Y(2,:)=1; Y(3,:)=0; Y(3,1:17)=1;
te=mod((1:size(X,1))',4)==1;
m=SetALLParams(struct('name',{{'BalancedBR'}}));
p=m.param{1}; p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
p.joint=br_joint_options(true); p.joint.adaptive=false; p.joint.f1Blend=.25;
m.param{1}=p;
before=rng;
for A={sparse(X),X+.01*reshape(sin(1:numel(X)),size(X))}
    d=struct('data',A{1},'target',Y,'indices',te);
    o=struct('storeScores',true,'storePredictions',true,'verbose',false,...
        'methods',{{'JointGCV','F1GCV',m}});
    [~,~,v,a]=mlc_run(d,o);
    assert(isequal(a.gcv{1},a.gcv{2}) && isequaln(a.scores{1},a.scores{2}));
    assert(isequaln(v(6:end,1,1),v(6:end,1,2)));
    assert(isequal(a.decision{2},a.decision{3}) && isequal(a.predictions{2},a.predictions{3}));
    assert(~any(a.predictions{2}(te,1)) && all(a.predictions{2}(te,2)));
    assert(isempty(intersect(a.decision{2}.f1Labels,a.decision{2}.adjustedLabels)));
    d.target(:,te)=1-d.target(:,te);
    o.methods={'F1GCV'};
    [~,~,~,b]=mlc_run(d,o);
    assert(isequal(a.decision{2},b.decision{1}) && isequaln(a.scores{2},b.scores{1}));
    assert(isequal(a.predictions{2},b.predictions{1}) && isequal(before,rng));
end
for value={NaN,Inf,-.1,1.1,[0 .1]}
    p.joint.f1Blend=value{1}; failed=false;
    try
        br_joint_sample(p,122,8);
    catch
        failed=true;
    end
    assert(failed);
end
fprintf('PASS F1GCV cutoff evidence, set bonuses, score parity and holdout isolation.\n');
end

function test_cuts()
% Direct enumeration with off-grid bases, tied scores and sampled support.
changed=0;
for run=1:12
    Y=double(rand(8,95)<.38); Y(1,:)=0; Y(2,:)=1;
    Y(3:4,:)=0; Y(3:4,1:20)=1;
    s=sum(Y,2); fullSupport=s; fullSupport(4)=21;
    Z=.2*Y+.4*rand(size(Y)); Z(:,1:5)=.25;
    cut=.18+.28*rand(size(s)); c=br_cut_counts([],Z,Y);
    a=br_f1_cuts(cut,c,Z,Y,s,fullSupport,20,.25,20);
    assert(isequal(cut,br_f1_cuts(cut,c,Z,Y,s,fullSupport,20,0,20)));
    H=bsxfun(@ge,Z,cut);
    micro=2*nnz(H & Y)/(nnz(H)+nnz(Y));
    ref=cut;
    for i=find(fullSupport>20 & s>0 & s<size(Z,2))'
        tp=nnz(H(i,:) & Y(i,:)); pp=nnz(H(i,:));
        cost=(micro+2*tp/(pp+s(i)))/2;
        best=0; target=cut(i);
        for t=c.grid(end:-1:1)
            P=Z(i,:)>=t;
            dt=nnz(P & Y(i,:))-tp; dp=nnz(P)-pp;
            if 2*dt>micro*dp && 2*dt-cost*dp>best
                best=2*dt-cost*dp; target=t;
            end
        end
        t=cut(i)+(.25*s(i)/(s(i)+20))*(target-cut(i));
        P=Z(i,:)>=t;
        dt=nnz(P & Y(i,:))-tp; dp=nnz(P)-pp;
        if 2*dt>=max(micro*dp,cost*dp), ref(i)=t; end
    end
    assert(norm(a-ref,inf)<1e-12);
    changed=changed+nnz(a~=cut);
    P=bsxfun(@ge,Z,a);
    assert(2*nnz(P & Y)/(nnz(P)+nnz(Y))>=micro-1e-12);
end
assert(changed>0);
end

function test_bonus_pages()
for L=[1 5]
    Z=rand(L,22); cut=.23*ones(L,1);
    sets=struct('patterns',double(rand(L,3)<.45),'prior',[.5;.3;.1],'weight',ones(L,1));
    H=bsxfun(@ge,Z,cut);
    bonuses=[.25 0 1 0 .5];
    [allH,~,use]=br_set_decode(Z,cut,H,sets,bonuses);
    for j=1:numel(bonuses)
        ref=br_set_decode(Z,cut,H,sets,bonuses(j));
        assert(isequal(allH(:,:,j),ref));
        if bonuses(j)==0, assert(~any(use(:,:,j))); end
    end
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
