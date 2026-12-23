function [cuts,globalCut]=br_fit_cuts(counts,support,p,betas)
%BR_FIT_CUTS Shrink label-specific F-beta cutoffs to a pooled cutoff.
%   Use descending cutoffs so that the first maximum keeps the highest
%   cutoff on a tie. Several betas can share one pair of cumulative counts.
%   The nonempty safeguard is applied only at inference.
if nargin<4, betas=p.beta; end
tp=cumsum(counts.tp(:,end:-1:1),2);
pred=cumsum(counts.predicted(:,end:-1:1),2);
support=full(double(support(:)));
weight=double(p.shrink)*support./(support+double(p.rareCount));
weight(~any(tp,2))=0;
grid=counts.grid(end:-1:1);
globalTP=sum(tp,1); globalPred=sum(pred,1);
% Stack small candidate grids and otherwise stream one beta at a time.
if numel(betas)>1 && numel(betas)*numel(tp)<=2^17
    b=reshape(full(double(betas)),1,1,[]).^2;
    [~,g]=max(globalTP./max(eps,sum(support).*b+globalPred),[],2);
    globalCut=reshape(grid(g),1,[]);
    [~,k]=max(tp./max(eps,b.*support+pred),[],2);
    local=reshape(grid(k),numel(support),[]);
    cuts=globalCut+weight.*(local-globalCut);
    return
end
cuts=zeros(numel(support),numel(betas));
globalCut=zeros(1,numel(betas));
for i=1:numel(betas)
    % The constant multiplier 1+beta^2 has no effect on the maximizer.
    b=double(betas(i))^2;
    [~,g]=max(globalTP./max(eps,b*sum(support)+globalPred));
    globalCut(i)=grid(g);
    score=tp./max(eps,bsxfun(@plus,b*support,pred));
    [~,k]=max(score,[],2);
    local=reshape(grid(k),[],1);
    cuts(:,i)=grid(g)+weight.*(local-grid(g));
end
end
