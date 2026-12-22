function test_metrics()
%TEST_METRICS Check all 15 measures against direct definitions.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path;
restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(fullfile(root,'eval'),fullfile(root,'function','Threshold'));

S=[-1 -1 -3 -2; 0 0 0 0; 2 2 0 -2; 2 3 2 -1; 1 0 -1 -2; 0 -1 -2 -3];
Y=[0 1 1 0;1 0 0 0;1 1 1 0;0 0 0 0;1 1 1 0;0 1 0 0];
P=double(S>.5);
for n=[1 6]
    for L=[1 2 4]
        a=Y(1:n,1:L); b=S(1:n,1:L); c=P(1:n,1:L);
        expected=direct(a,b,c);
        compare(Evaluation(a,b,c),expected);
        compare(Evaluation(sparse(a),sparse(b),sparse(c)),expected);
        compare(Evaluation(2*a-1,b,2*c-1),expected);
    end
end
r=Evaluation(Y,S,P);
g=Evaluation(Y,[],P,'core');
assert(isequal(fieldnames(g),{'exact';'hamming';'macroF1';'microF1'}));
assert(g.exact==r.exact && g.hamming==r.hamming && g.microF1==r.microF1 && g.macroF1==r.macroF1);
assert(Exact_match(P',Y')==r.exact && Hamming_score(P',Y')==r.hamming);
[~,~,~,f]=LabelBasedMeasure(Y',P'); assert(abs(f-r.macroF1)<1e-12);
[~,~,~,f]=ExampleBasedMeasure(Y',P');
assert(abs(f-mean(2*sum(Y & P,2)./max(1,sum(Y+P,2))))<1e-12);
assert(MicroFMeasure(Y',P')==r.microF1 && MicroFMeasure(Y',zeros(size(P')))==0);
assert(Average_precision(S',Y')==r.pre && One_error(S',Y')==r.one);
assert(coverage(S',Y')==r.cov && Ranking_score(S',Y')==r.rank);
p=evalPrecision(S,Y,5); d=evalnDCG(S,Y,5);
assert(isequal(p([1 3 5]),[r.top1;r.top3;r.top5]));
assert(isequal(d([1 3 5]),[r.dcg1;r.dcg3;r.dcg5]));
[pooled,macro]=AVGauc(Y',S');
assert(macro==r.auc && pooled==auc(Y(:),S(:)'));
assert(auc([1 0],[5 5])==.5 && isnan(auc([1 1],[3 4])));
% Two equal decisions, different orders. An all-negative score vector must
% not select a label twice after its winning score has been removed.
a=Evaluation([1 0 0],[-1 -2 -3],zeros(1,3));
b=Evaluation([1 0 0],[-3 -2 -1],zeros(1,3));
assert(a.pre==1 && b.pre==1/3 && a.rank==1 && b.rank==0);
assert(a.top3==1/3 && a.top5==a.top3 && b.one==1);
% Cross a workspace boundary using sparse labels, singleton positive rows
% and known strict order. Every column has both classes.
y=speye(513);
r=Evaluation(y,y,y);
assert(r.pre==1 && r.rank==1 && r.auc==1 && r.dcg5==1);

% Check compact scoring with implicit zeros, negative scores, ties,
% positive labels with zero score, and empty rows and columns.
s=zeros(12,43); y=s;
s(1,[4 9 38])=[-1 1 1]; s(2,23)=-1;
s(3,[1 7 8])=[-1 -1 -1]; s(4,2)=2;
y(1,[2 4 38])=1; y(2,[4 9 21 23])=1; y(3,[1 7 42])=1;
expected=direct(y,s,s>0);
compare(Evaluation(sparse(y),sparse(s),sparse(s>0)),expected);
compare(Evaluation(sparse(y'),sparse(s'),sparse(s'>0)),direct(y',s',s'>0));
compare(Evaluation(sparse(y),sparse(12,43),sparse(y)),direct(y,zeros(size(y)),y));
s(9,41)=NaN;
reject(@()Evaluation(sparse(y),sparse(s),sparse(y)));
% A dense score buffer for this input alone would need 20 GB.
z=speye(50000);
r=Evaluation(z,z,z);
assert(r.pre==1 && r.auc==1 && r.rank==1 && r.dcg5==1 && r.top1==1);

assert(isequal(Thresholding([.5 .6]),[0 1]));
assert(isequal(Thresholding([2 2],struct('param',[1.5;2])),[1 0]));
t=struct('type','Rcut','param',2);
assert(isequal(Thresholding(sparse(S(1:2,:)),t),[1 1 0 0;1 1 0 0]));
t=rmfield(t,'param');
train=[1 0 1 0;1 0 0 0;0 0 0 0];
assert(isequal(sum(Thresholding(S,t,train),2),ones(6,1)));
t.type='pcut';
H=Thresholding(S,t,2*train-1);
assert(isequal(sum(H,1),[4 0 2 0]));
t.param=[2 1 0 0];
assert(isequal(Thresholding([1 1 1 1;1 1 1 1],t),[1 1 0 0;1 0 0 0]));
assert(isequal(size(Thresholding(zeros(0,4),rmfield(t,'param'),train)),[0 4]));
reject(@()Thresholding(S,rmfield(t,'param')));
reject(@()Thresholding(S,struct('type','RCut','param',4.5)));
reject(@()Thresholding(S,struct('type','PCut','param',[7 0 0 0])));
reject(@()Evaluation(Y,S(1,:),P));
reject(@()Evaluation(Y,S,Y+.5));
reject(@()Evaluation(0,NaN,1));
fprintf('PASS all metric fields, score ties, sparse blocks and SCut/RCut/PCut.\n');
end

function r=direct(Y,S,P)
[n,L]=size(Y);
q=[1 3 5]; top=zeros(1,3); dcg=top;
cov=0; pre=0; rank=0; eligible=0;
for i=1:n
    [~,id]=sortrows([-S(i,:)' (1:L)'],[1 2]);
    good=find(Y(i,id)); bad=find(~Y(i,id));
    for j=1:3
        k=min(q(j),L); w=1./log2(2:k+1);
        top(j)=top(j)+mean(Y(i,id(1:k)));
        if ~isempty(good)
            dcg(j)=dcg(j)+sum(w.*reshape(Y(i,id(1:k)),1,[]))/sum(w(1:min(k,numel(good))));
        end
    end
    if ~isempty(good)
        cov=cov+max(good)-1;
        pre=pre+mean((1:numel(good))./reshape(good,1,[]));
        if ~isempty(bad)
            wins=0;
            for a=id(good)'
                for b=id(bad)', wins=wins+(S(i,a)>S(i,b)); end
            end
            rank=rank+wins/(numel(good)*numel(bad));
            eligible=eligible+1;
        end
    end
end
r.top1=top(1)/n; r.top3=top(2)/n; r.top5=top(3)/n;
r.dcg1=dcg(1)/n; r.dcg3=dcg(2)/n; r.dcg5=dcg(3)/n;
area=0; used=0; f=0;
for j=1:L
    good=find(Y(:,j)); bad=find(~Y(:,j));
    if ~isempty(good) && ~isempty(bad)
        wins=0;
        for a=good'
            for b=bad'
                wins=wins+(S(a,j)>S(b,j))+.5*(S(a,j)==S(b,j));
            end
        end
        area=area+wins/(numel(good)*numel(bad));
        used=used+1;
    end
    f=f+2*nnz(Y(:,j) & P(:,j))/max(1,nnz(Y(:,j))+nnz(P(:,j)));
end
r.auc=area/used;
r.exact=mean(all(Y==P,2)); r.hamming=mean(Y(:)==P(:));
r.macroF1=f/L; r.microF1=2*nnz(Y & P)/max(1,nnz(Y)+nnz(P));
r.cov=cov/n; r.pre=pre/n; r.rank=rank/eligible; r.one=1-r.top1;
end

function compare(a,b)
assert(isequal(fieldnames(a),fieldnames(b)));
for k=fieldnames(a)'
    x=a.(k{1}); y=b.(k{1});
    assert((isnan(x)&&isnan(y)) || abs(x-y)<1e-12);
end
end

function reject(fn)
try
    fn();
catch
    return
end
error('MLC:Test','Expected invalid input to be rejected.');
end
