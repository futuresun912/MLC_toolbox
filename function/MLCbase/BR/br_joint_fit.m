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
    % All betas share the same fold-specific constant columns. For a
    % nonempty training fold, compute each fallback label just once.
    scores(s==0,:)=0; scores(s==nt,:)=1;
    fallback=[];
    if nnz(empty)==nnz(empty(val))
        active=find(s>0);
        [~,top]=max(scores(active,:),[],1);
        fallback=reshape(active(top),1,[])+L*(0:numel(val)-1);
    end
    cuts=br_fit_cuts(part,s,p,betas);
    % Flatten (example, beta) into columns, then treat bonuses as pages.
    % Without recurring sets every bonus has the same utility.
    grid=bonuses;
    if isempty(sets.patterns), grid=0; end
    pages=numel(betas)*numel(grid)*numel(val);
    if pages*max(L,size(sets.patterns,2))<=2^18
        D=reshape(scores-reshape(cuts,L,1,[]),L,[]);
        H=D>=0;
        if ~isempty(fallback)
            ids=fallback(:)+L*numel(val)*(0:numel(betas)-1);
            H(ids(~any(H,1)))=true;
        end
        P=br_set_decode(D,0,H,sets,grid);
        P=reshape(P,L,numel(val),[]);
        miss=reshape(sum(any(P~=truth,1),2),1,[]);
        tp=reshape(sum(P & truth,2),L,[]);
        den=positives+reshape(sum(P,2),L,[]);
        q=objective(miss,tp,den,L,numel(val),weights);
        utility=utility+numel(val)/m*reshape(q,numel(betas),[]);
    else
        for b=1:numel(betas)
            H=bsxfun(@ge,scores,cuts(:,b));
            if ~isempty(fallback), H(fallback(~any(H,1)))=true; end
            q=decision_grid(H,scores,cuts(:,b),truth,positives,sets,grid,weights);
            utility(b,:)=utility(b,:)+numel(val)/m*q;
        end
    end
end
[~,idx]=max(utility(:));
[b,j]=ind2sub(size(utility),idx);
p.beta=betas(b);
model.decision=struct('betas',betas,'bonuses',bonuses,'utility',utility,...
    'beta',p.beta,'bonus',bonuses(j),'rows',n,'validationRows',m);
if adaptive, model.decision.contextWeight=alpha; end
auto=isfield(o,'auto') && o.auto;
sets=[];
if bonuses(j)>0, sets=dictionary(Y,support,o.maxSets,first,freq,n,power); end
[model,policies]=calibrate(model,p,counts,Z,Y,support,fullSupport,sets,auto);
if auto
    names={'guarded','under','all'};
    q=validate_policies(p,Z(:,1:m),Y(:,1:m),fullSupport,bonuses(j),power,weights);
    [~,k]=max(q);
    model.decision.strategyNames=names;
    model.decision.strategyUtility=q;
    model.decision.strategy=names{k};
    if k>1, model.relaxedThreshold=policies(:,k); end
end
end

function q=validate_policies(p,Z,Y,fullSupport,bonus,power,weights)
% Condition on the selected beta, bonus and score map. Refit only the
% decision layer, using the same bounded validation sample as the grid.
[L,m]=size(Y);
q=zeros(1,3);
score=q;
for fold=1:3
    val=fold:3:m;
    fit=true(1,m); fit(val)=false;
    A=Y(:,fit); T=Z(:,fit); nt=size(A,2);
    s=sum(A,2); truth=logical(Y(:,val));
    total=fullSupport(:)-sum(truth,2);
    candidate=struct('active',s>0,'constantOne',s==nt,...
        'nonempty',all(any(A,1)),'decision',struct('bonus',bonus));
    sets=[];
    if bonus>0
        [keys,~,f]=pattern_index(A,true);
        sets=dictionary(A,s,p.joint.maxSets,keys,f,nt,power);
    end
    [candidate,cuts]=calibrate(candidate,p,br_cut_counts([],T,A),T,A,s,total,sets,true);
    for k=1:3
        if k>1 && isequal(cuts(:,k),cuts(:,k-1))
            score(k)=score(k-1);
            continue
        end
        candidate.relaxedThreshold=cuts(:,k);
        H=br_decisions(candidate,Z(:,val));
        score(k)=objective(nnz(any(H~=truth,1)),sum(H & truth,2),...
            sum(H,2)+sum(truth,2),L,numel(val),weights);
    end
    q=q+(numel(val)/m)*score;
end
end

function [model,policies]=calibrate(model,p,counts,Z,Y,support,fullSupport,sets,auto)
o=p.joint; n=size(Y,2);
[model.threshold,model.globalCut]=br_fit_cuts(counts,support,p);
limit=0;
if isfield(o,'tailSupport'), limit=double(o.tailSupport); end
balance=isfield(o,'balanceSupport') && o.balanceSupport;
guard=isfield(o,'guard') && o.guard;
if isfield(o,'f1Blend') && o.f1Blend>0
    original=model.threshold;
    [model.threshold,hits,votes]=br_f1_cuts(original,counts,Z,Y,support,fullSupport,limit,...
        double(o.f1Blend),double(p.rareCount));
    model.decision.f1Labels=find(model.threshold~=original);
elseif limit>0 || balance || auto
    H=bsxfun(@ge,Z,model.threshold);
    hits=sum(H & Y,2); votes=sum(H,2);
end
if limit>0
    original=model.threshold;
    [model.threshold,hits,votes]=br_tail_cuts(original,counts,Z,Y,support,fullSupport,limit,hits,votes,guard,auto);
    model.decision.adjustedLabels=find(model.threshold<original);
    if auto, model.decision.raisedRareLabels=find(model.threshold>original); end
end
if balance
    original=model.threshold;
    model.threshold=br_support_cuts(original,counts,n,support,fullSupport,limit,hits,votes,guard);
    model.decision.raisedLabels=find(model.threshold>original);
    model.decision.loweredLabels=find(model.threshold<original);
end
if model.decision.bonus>0
    model.sets=sets;
    if guard && ~isempty(model.sets.patterns)
        % Sum the corrected ridge scores as a linear estimate of label
        % count. Fit the tolerance on this training sample only.
        err=sum(Z,1)-sum(Y,1);
        model.decision.countTolerance=1.25*sqrt(mean(err.^2));
        model.sets.maxCount=sum(model.sets.patterns,1)+model.decision.countTolerance;
    end
end
policies=[];
if auto
    % Pool the pre-balance votes. Move halfway toward half the pooled
    % Micro-F1, only downwards, and never for rare or constant labels.
    anchor=sum(hits)/max(1,sum(votes)+sum(support));
    t=model.threshold;
    relaxed=t;
    r=fullSupport(:)>limit & support>0 & support<n & t>anchor;
    relaxed(r)=(t(r)+anchor)/2;
    under=relaxed;
    under(votes>=support)=t(votes>=support);
    policies=[t under relaxed];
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
n=size(Y,2);
alpha=1;
if ~adaptive && numel(F)+numel(E)>2^19
    % Only the adaptive fit needs all corrections for a pooled weight.
    % Bound the triangular solve and corrections on wide designs.
    step=min(512,max(1,floor(2^19/max(size(F,1),size(E,1)))));
    for k=1:step:n
        q=k:min(k+step-1,n);
        panel=F(:,q);
        h=1/n+sum((R\panel).^2,1);
        d=bsxfun(@plus,W*panel,offset)-bsxfun(@times,E(:,q),h);
        Z(:,q)=Z(:,q)+bsxfun(@rdivide,d,max(eps,1-h));
    end
    context=struct('columns',cols,'weights',W,'bias',offset-W*mu);
    return
end
h=1/n+sum((R\F).^2,1);
correction=bsxfun(@plus,W*F,offset)-bsxfun(@times,E,h);
correction=bsxfun(@rdivide,correction,max(eps,1-h));
if adaptive
    % Minimize ||E - alpha * correction||_F^2 over [0,1]. Pooling
    % avoids estimating a separate mixing weight from very few positives.
    alpha=max(0,min(1,(E(:)'*correction(:))/max(eps,correction(:)'*correction(:))));
    W=alpha*W; offset=alpha*offset;
end
if alpha==1
    Z=Z+correction;
elseif alpha>0
    Z=Z+alpha*correction;
end
context=struct('columns',cols,'weights',W,'bias',offset-W*mu);
end

function [first,group,freq]=pattern_index(Y,enabled)
first=[]; group=[]; freq=[];
if ~enabled, return; end
% Pack each group of 32 binary labels exactly into a double for sorting.
L=size(Y,1); j=1:L;
if L<=32
    code=(2.^mod(-j,32))*Y;
    [~,first,group]=unique(code');
else
    pack=sparse(ceil(j/32),j,2.^mod(-j,32),ceil(L/32),L);
    [~,first,group]=unique(full(pack*Y)','rows');
end
% If all patterns are unique, no training subset can repeat a pattern.
if numel(first)<size(Y,2), freq=accumarray(group,1); end
end

function sets=dictionary(Y,support,limit,first,freq,n,power)
sets=struct('patterns',[],'prior',[],'weight',[]);
if isempty(freq), return; end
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
% Stream one bonus at a time. Recount the full output for widespread
% replacements and update just the changed columns otherwise.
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
        if nnz(use)*3>N
            miss(j)=nnz(any(P~=Y,1));
            tp(:,j)=sum(P & Y,2);
            den(:,j)=positives+sum(P,2);
            continue
        end
        pred=P(:,use); z=Y(:,use); base=H(:,use);
        miss(j)=miss(j)+nnz(any(pred~=z,1))-nnz(wrong(use));
        tp(:,j)=tp(:,j)+sum(pred & z,2)-sum(base & z,2);
        den(:,j)=den(:,j)+sum(pred,2)-sum(base,2);
    end
end
q=objective(miss,tp,den,L,N,weights);
end

function q=objective(miss,tp,den,L,N,weights)
B=size(tp,2);
tp=2*tp;
hits=sum(tp,1); total=sum(den,1);
% Total false positives plus false negatives equals the total number
% of positive entries in H and Y minus twice the true-positive count.
scores=[1-miss/N;1-(total-hits)/(N*L);sum(tp./max(1,den),1)/L;hits./max(1,total)];
q=zeros(1,B);
for j=1:B
    q(j)=scores(:,j)'*weights;
end
end
