function test_ridge()
%TEST_RIDGE Compare BR and first-order chains with independent augmented fits.
root=fileparts(fileparts(mfilename('fullpath')));
before=path; state=rng;
guard=onCleanup(@()reset(before,state)); %#ok<NASGU>
f=fullfile(root,'function');
addpath(fullfile(f,'Process','CC'),fullfile(f,'MLCbase','BR'), ...
    fullfile(f,'base','ridge_regression'),fullfile(f,'Ensemble','ECC'), ...
    fullfile(f,'Threshold'));
rng(751,'twister');
m.base.name='ridge'; m.base.param.lambda=.25;
m.name={'BR'}; m.param={''};
for shape={[21 8],[9 16],[10 9],[1 3]}
    n=shape{1}(1); d=shape{1}(2);
    X=randn(n,d); T=randn(6,d); X(:,3)=X(:,1);
    Y=double(rand(n,7)<.35); Y(:,2)=0; Y(:,6)=1;
    for sp=[false true]
        if sp, X=sparse(X); Y=sparse(Y); T=sparse(T); end
        [B,time]=BR_train(X,Y,m);
        [S,predTime]=BR_test(X,Y,T,B,m);
        check_time(time); check_time(predTime);
        [expected,W]=direct(X,Y,T,m.base.param.lambda);
        assert(norm(S-expected,'fro')<1e-9 && norm([B{:}]-W,'fro')<1e-9);
        assert(isequal(size(BR_test(X,Y,T([],:),B,m)),[0 7]));
        a=m; a.name={'rCC'};
        [C,time]=rCC_train(X,Y,a);
        check_time(time);
        assert(isequal(sort(C{end}),1:7));
        for hard=[false true]
            if hard, a.param{1}=struct('th',struct('type','SCut','param',.31)); end
            [S,predTime]=rCC_test(X,Y,T,C,a);
            check_time(predTime);
            expected=reference_chain(X,Y,T,C,a);
            assert(norm(S-expected,'fro')<1e-9);
            assert(isequal(size(rCC_test(X,Y,T([],:),C,a)),[0 7]));
        end
        a.param{1}.th.param=linspace(.2,.45,7);
        S=rCC_test([],[],T,C,a);
        assert(norm(S-reference_chain(X,Y,T,C,a),'fro')<1e-9);
        check=randn(n,3);
        [B,back,t]=ridge_train(X,check,m);
        [S,~,p]=ridge_test(X,check,T,B,m);
        assert(t>=0 && p>=0 && isequal(back,m));
        assert(norm(S-direct(X,check,T,.25),'fro')<1e-9);
    end
end
% Stale inverses from a different fold must never override a standalone fit.
m.base.invX=zeros(4,1); Y=ones(1,1);
B=ridge_train(X,Y,m);
assert(norm(B)>0);
m.name={'CPLST'}; assert(~any(ridge_train(X,Y,m)));
m.base=rmfield(m.base,'invX');
assert(~any(ridge_train(zeros(0,3),zeros(0,1),m)));
% Exercise reverse block order in the wide dual solve. A D-by-D Gram
% would take over 8 GiB on this 12-by-32769 sparse input.
X=sprand(12,32769,.0005); T=sprand(3,32769,.0005);
Y=double(rand(12,35)<.3);
m.name={'rCC'};
C=rCC_train(X,Y,m);
S=rCC_test(X,Y,T,C,m);
for k=1:size(Y,2)
    j=C{end}(k);
    A=[ones(size(X,1),1) X];
    if k>1, A=[A Y(:,C{end}(k-1))]; end
    expected=A'*((full(A*A')+.25*eye(12))\Y(:,j));
    assert(norm(C{j}-expected)<1e-9);
end
assert(all(isfinite(S(:))));
% Simulate a chain with missing middle labels and a completely empty member.
X=randn(18,5); T=randn(4,5); Y=double(rand(18,6)<.5); Y(:,3)=0;
Y(:,end)=0; Y(1,end)=1;
m.name={'ECC','rCC'}; m.param={SetECCParameter([]),''};
m.param{1}.numM=4; m.param{1}.numN=.5; m.param{1}.numF='0.6*numF';
[B,time]=ECC_train(X,Y,m); [S,pt]=ECC_test(X,Y,T,B,m);
ref=zeros(size(S));
for k=1:4
    r=B{k+4}; c=B{k+8};
    assert(numel(r)==9 && numel(c)==3);
    check_time(time{k}); check_time(pt{k});
    active=any(Y(r,:),1);
    ref(:,active)=ref(:,active)+reference_chain(X(r,c),Y(r,active),T(:,c),B{k},m);
end
assert(norm(S-ref/4,'fro')<1e-9 && ~any(S(:,3)));
cut=linspace(.15,.8,size(Y,2));
m.param{2}=struct('th',struct('type','SCut','param',cut));
S=ECC_test(X,Y,T,B,m);
ref=zeros(size(S));
for k=1:4
    r=B{k+4}; c=B{k+8}; active=any(Y(r,:),1);
    chain=m; chain.param=m.param(2); chain.param{1}.th.param=cut(active);
    ref(:,active)=ref(:,active)+reference_chain(X(r,c),Y(r,active),T(:,c),B{k},chain);
end
assert(norm(S-ref/4,'fro')<1e-9);
Y(:)=0; m.name={'ECC'}; m.param={SetECCParameter([])};
B=ECC_train(X,Y,m); S=ECC_test(X,Y,T,B,m);
assert(isequal(S,zeros(4,6)));
fprintf('PASS shared ridge, first-order chains, wide sparse input and ECC label mapping.\n');
end

function S=reference_chain(X,Y,T,C,m)
S=zeros(size(T,1),size(Y,2)); order=C{end};
for k=1:numel(order)
    j=order(k); A=X; Q=T;
    if k>1
        prev=order(k-1); score=S(:,prev);
        if isfield(m.param{1},'th')
            cut=m.param{1}.th.param;
            if ~isscalar(cut), cut=cut(prev); end
            score=double(score>cut);
        end
        A=[X Y(:,prev)]; Q=[T score];
    end
    [S(:,j),W]=direct(A,Y(:,j),Q,m.base.param.lambda);
    assert(norm(C{j}-W)<1e-9);
end
end

function [S,W]=direct(X,Y,T,lambda)
A=[ones(size(X,1),1) full(X)]; p=size(A,2);
W=[A;sqrt(lambda)*eye(p)]\[full(Y);zeros(p,size(Y,2))];
S=[ones(size(T,1),1) full(T)]*W;
end

function check_time(t)
assert(iscell(t) && all(cellfun(@isscalar,t)) && all([t{:}]>=0));
end

function reset(before,state)
path(before); rng(state);
end
