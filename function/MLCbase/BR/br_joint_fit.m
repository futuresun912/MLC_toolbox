function model=br_joint_fit(model,Z,Y,p,fullSupport)
%BR_JOINT_FIT Learn a residual map and tune label-set decisions.
%   Z and Y are labels by sampled training examples in randomized order.
%   The ridge smoother below conditions on the base leave-one-response-out
%   design. Its diagonal correction is not nested CV of the whole pipeline.
o=p.joint;
Y=full(double(Y));
[L,n]=size(Y);
support=sum(Y,2);
if nargin<5, fullSupport=support; end
% Options saved with the original joint presets have none of these fields.
adaptive=isfield(o,'adaptive') && o.adaptive;
power=1;
if isfield(o,'supportPower'), power=double(o.supportPower); end
alpha=0;
% Limit the context width by prevalence. Every label is still predicted.
variable=find(support>0 & support<n);
[~,order]=sort(min(support(variable),n-support(variable)),'descend');
cols=variable(order(1:min(numel(order),double(o.maxContext))));
if ~isempty(cols)
    [context,Z,alpha]=residual_map(Z,Y,cols,double(o.ridge),adaptive);
    if alpha>0, model.context=context; end
end
% Respect constant columns during both calibration and prediction.
Z(~model.active,:)=0; Z(model.constantOne,:)=1;
% Evaluate candidate cutoffs and bonuses on held-out groups. Their labels
% do not enter that group's thresholds, pattern counts or support weights.
% Only the decision search is split here. The score map stays fixed.
betas=double(o.betas(:)); bonuses=double(o.bonuses(:));
if o.maxSets==0, bonuses=0; end
weights=double(o.weights(:))/sum(double(o.weights(:)));
utility=zeros(numel(betas),numel(bonuses));
m=min([n 4096 max(3,floor(2^20/L))]);
[counts,bins]=joint_counts(Z,Y,m);
% Each validation fold removes counts from a common list of keys. A key
% represents a binary pattern only, never a statistic fitted to validation.
[first,group,freq]=pattern_index(Y,any(bonuses));
empty=~any(Y,1);
for fold=1:3
    val=fold:3:m;
    truth=logical(Y(:,val)); scores=Z(:,val);
    if isempty(bins)
        part=br_cut_counts([],scores,truth);
    else
        rows=(fold-1)*L+(1:L);
        part=struct('grid',counts.grid,'tp',bins.tp(rows,:),'predicted',bins.predicted(rows,:));
    end
    part.tp=counts.tp-part.tp;
    part.predicted=counts.predicted-part.predicted;
    positives=sum(truth,2);
    s=support-positives;
    nt=n-numel(val);
    subset=freq;
    if ~isempty(freq), subset=freq-accumarray(group(val),1,size(freq)); end
    sets=dictionary(Y,s,o.maxSets,first,subset,nt,power);
    layer=struct('active',s>0,'constantOne',s==nt,'nonempty',nnz(empty)==nnz(empty(val)));
    cuts=br_fit_cuts(part,s,p,betas);
    for b=1:numel(betas)
        layer.threshold=cuts(:,b);
        [H,S]=br_decisions(layer,scores);
        q=decision_grid(H,S,layer.threshold,truth,positives,sets,bonuses,weights);
        utility(b,:)=utility(b,:)+numel(val)/m*q;
    end
end
[~,idx]=max(utility(:));
[b,j]=ind2sub(size(utility),idx);
p.beta=betas(b);
[model.threshold,model.globalCut]=br_fit_cuts(counts,support,p);
model.decision=struct('betas',betas,'bonuses',bonuses,'utility',utility,...
    'beta',p.beta,'bonus',bonuses(j),'rows',n,'validationRows',m);
if adaptive, model.decision.contextWeight=alpha; end
limit=0;
if isfield(o,'tailSupport'), limit=double(o.tailSupport); end
if isfield(o,'f1Blend') && o.f1Blend>0
    original=model.threshold;
    model.threshold=br_f1_cuts(original,counts,Z,Y,support,fullSupport,limit,...
        double(o.f1Blend),double(p.rareCount));
    model.decision.f1Labels=find(model.threshold~=original);
end
if limit>0
    original=model.threshold;
    model.threshold=br_tail_cuts(original,counts,Z,Y,support,fullSupport,limit);
    model.decision.adjustedLabels=find(model.threshold<original);
end
if bonuses(j)>0
    model.sets=dictionary(Y,support,o.maxSets,first,freq,n,power);
end
end

function [counts,bins]=joint_counts(Z,Y,m)
% The first m columns are assigned round-robin to three validation folds.
% Stack triples so one histogram gives per-fold bins, including a
% zero-padded last triple. Zero entries never reach the smallest cutoff.
L=size(Y,1);
% Keep extra bins and slices bounded on very wide problems.
if L>512
    counts=br_cut_counts([],Z,Y); bins=[]; return
end
z=Z(:,1:m); y=Y(:,1:m);
last=3*ceil(m/3);
if last>m
    z(:,last)=0; y(:,last)=0;
end
bins=br_cut_counts([],reshape(z,3*L,[]),reshape(y,3*L,[]));
counts=struct('grid',bins.grid,...
    'tp',reshape(sum(reshape(bins.tp,L,3,[]),2),L,[]),...
    'predicted',reshape(sum(reshape(bins.predicted,L,3,[]),2),L,[]));
if m<size(Y,2)
    counts=br_cut_counts(counts,Z(:,m+1:end),Y(:,m+1:end));
end
end

function [context,Z,alpha]=residual_map(Z,Y,cols,ridge,adaptive)
F=br_joint_features(Z,cols);
mu=mean(F,2); F=bsxfun(@minus,F,mu);
E=Y-Z; offset=mean(E,2);
G=F*F'; d=size(G,1);
G(1:d+1:end)=G(1:d+1:end)+ridge;
R=chol(G,'lower');
W=(R'\(R\(F*E')))';
% The intercept is unpenalized. Leaving out residual i changes the fitted
% correction to (fitted_i - h_i*E_i)/(1-h_i), conditional on F.
h=1/size(Y,2)+sum((R\F).^2,1);
correction=bsxfun(@plus,W*F,offset)-bsxfun(@times,E,h);
correction=bsxfun(@rdivide,correction,max(eps,1-h));
alpha=1;
if adaptive
    % Minimize ||E - alpha * correction||_F^2 over [0,1]. Pooling
    % avoids estimating a separate mixing weight from very few positives.
    alpha=max(0,min(1,(E(:)'*correction(:))/max(eps,correction(:)'*correction(:))));
    W=alpha*W; offset=alpha*offset;
end
Z=Z+alpha*correction;
context=struct('columns',cols,'weights',W,'bias',offset-W*mu);
end

function [first,group,freq]=pattern_index(Y,enabled)
first=[]; group=[]; freq=[];
if ~enabled, return; end
% Pack each group of 32 binary labels exactly into a double for sorting.
L=size(Y,1); j=1:L;
pack=sparse(ceil(j/32),j,2.^mod(-j,32),ceil(L/32),L);
[~,first,group]=unique(full(pack*Y)','rows');
freq=accumarray(group,1);
end

function sets=dictionary(Y,support,limit,first,freq,n,power)
sets=struct('patterns',[],'prior',[],'weight',[]);
[c,order]=sort(freq,'descend');
k=min(double(limit),nnz(c>=2));
if k==0, return; end
sets.patterns=Y(:,first(order(1:k)));
sets.prior=sqrt(c(1:k)/n);
% A rare positive should require stronger evidence to be overturned.
sets.weight=max(1,(mean(support)+1)./(support+1)).^power;
end

function q=decision_grid(H,S,threshold,Y,positives,sets,bonuses,weights)
[L,N]=size(Y); B=numel(bonuses);
if B>1 && ~isempty(sets.patterns) && N*B*max(L,size(sets.patterns,2))<=2^18
    % Small grids fit in memory together. Reduce all bonuses in one pass.
    P=br_set_decode(S,threshold,H,sets,bonuses);
    miss=reshape(sum(any(P~=Y,1),2),1,B);
    tp=reshape(sum(P&Y,2),L,B);
    den=positives+reshape(sum(P,2),L,B);
else
    % On larger grids stream one bonus at a time, updating only the
    % columns where a pattern replaced the independent decision.
    wrong=any(H~=Y,1);
    baseTP=sum(H & Y,2);
    baseDen=positives+sum(H,2);
    cols=ones(1,B);
    tp=baseTP(:,cols); den=baseDen(:,cols);
    miss=nnz(wrong)*cols;
    cache=[];
    if ~isempty(sets.patterns)
        for j=1:B
            if bonuses(j)==0, continue; end
            [P,cache,use]=br_set_decode(S,threshold,H,sets,bonuses(j),cache);
            if ~any(use), continue; end
            pred=P(:,use); z=Y(:,use); base=H(:,use);
            miss(j)=miss(j)+nnz(any(pred~=z,1))-nnz(wrong(use));
            tp(:,j)=tp(:,j)+sum(pred & z,2)-sum(base & z,2);
            den(:,j)=den(:,j)+sum(pred,2)-sum(base,2);
        end
    end
end
tp=2*tp;
hits=sum(tp,1); total=sum(den,1);
% Total false positives plus false negatives equals the total number
% of positive entries in H and Y minus twice the true-positive count.
scores=[1-miss/N;1-(total-hits)/numel(Y);sum(tp./max(1,den),1)/size(Y,1);hits./max(1,total)];
q=zeros(1,B);
for j=1:B
    q(j)=scores(:,j)'*weights;
end
end
