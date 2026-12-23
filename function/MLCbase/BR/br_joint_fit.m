function model=br_joint_fit(model,Z,Y,p)
%BR_JOINT_FIT Learn a residual map and tune label-set decisions.
%   Z and Y are labels by sampled training examples in randomized order.
%   The ridge smoother below conditions on the base leave-one-response-out
%   design. Its diagonal correction is not nested CV of the whole pipeline.
o=p.joint;
Y=full(double(Y));
[L,n]=size(Y);
support=sum(Y,2);
% Limit the context width by prevalence. Every label is still predicted.
variable=find(support>0 & support<n);
[~,order]=sort(min(support(variable),n-support(variable)),'descend');
cols=variable(order(1:min(numel(order),double(o.maxContext))));
if ~isempty(cols)
    [model.context,Z]=residual_map(Z,Y,cols,double(o.ridge));
end
% Respect constant columns during both calibration and prediction.
Z(~model.active,:)=0; Z(model.constantOne,:)=1;
counts=br_cut_counts([],Z,Y);
% Evaluate candidate cutoffs and bonuses on held-out groups. Their labels
% do not enter that group's thresholds, pattern counts or support weights.
% Only the decision search is split here. The score map stays fixed.
betas=double(o.betas(:)); bonuses=double(o.bonuses(:));
if o.maxSets==0, bonuses=0; end
weights=double(o.weights(:))/sum(double(o.weights(:)));
utility=zeros(numel(betas),numel(bonuses));
m=min([n 4096 max(3,floor(2^20/L))]);
for fold=1:3
    val=fold:3:m;
    train=true(1,n); train(val)=false;
    truth=Y(:,val); scores=Z(:,val);
    part=br_cut_counts([],scores,truth);
    part.tp=counts.tp-part.tp;
    part.predicted=counts.predicted-part.predicted;
    s=support-sum(truth,2);
    sets=dictionary(Y(:,train),s,o.maxSets);
    layer=struct('active',s>0,'constantOne',s==nnz(train),...
        'nonempty',all(any(Y(:,train),1)));
    for b=1:numel(betas)
        p.beta=betas(b);
        layer.threshold=br_fit_cuts(part,s,p);
        [H,S]=br_decisions(layer,scores);
        cache=[];
        for j=1:numel(bonuses)
            [P,cache]=br_set_decode(S,layer.threshold,H,sets,bonuses(j),cache);
            utility(b,j)=utility(b,j)+numel(val)/m*(decision_scores(P,truth)*weights);
        end
    end
end
[~,idx]=max(utility(:));
[b,j]=ind2sub(size(utility),idx);
p.beta=betas(b);
[model.threshold,model.globalCut]=br_fit_cuts(counts,support,p);
model.decision=struct('betas',betas,'bonuses',bonuses,'utility',utility,...
    'beta',p.beta,'bonus',bonuses(j),'rows',n,'validationRows',m);
if bonuses(j)>0
    model.sets=dictionary(Y,support,o.maxSets);
end
end

function [context,Z]=residual_map(Z,Y,cols,ridge)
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
Z=Z+bsxfun(@rdivide,correction,max(eps,1-h));
context=struct('columns',cols,'weights',W,'bias',offset-W*mu);
end

function sets=dictionary(Y,support,limit)
[L,n]=size(Y);
sets=struct('patterns',[],'prior',[],'weight',[]);
if limit==0, return; end
% Pack each group of 32 binary labels exactly into a double for sorting.
j=1:L;
pack=sparse(ceil(j/32),j,2.^mod(-j,32),ceil(L/32),L);
[~,first,group]=unique(full(pack*Y)','rows');
[c,order]=sort(accumarray(group,1),'descend');
k=min(double(limit),nnz(c>=2));
if k==0, return; end
sets.patterns=Y(:,first(order(1:k)));
sets.prior=sqrt(c(1:k)/n);
% A rare positive should require stronger evidence to be overturned.
sets.weight=max(1,(mean(support)+1)./(support+1));
end

function q=decision_scores(P,Y)
miss=P~=Y;
tp=2*sum(P & Y,2);
den=sum(P,2)+sum(Y,2);
q=[1-nnz(any(miss,1))/size(Y,2),1-nnz(miss)/numel(Y),...
   mean(tp./max(1,den)),sum(tp)/max(1,sum(den))];
end
