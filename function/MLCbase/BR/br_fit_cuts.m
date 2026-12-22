function [cuts,globalCut]=br_fit_cuts(counts,support,p)
%BR_FIT_CUTS Shrink label-specific F-beta cutoffs to a pooled cutoff.
%   The F-beta objective uses the raw threshold decisions. As in KernelBR
%   the nonempty prediction safeguard is applied only at inference.
tp=fliplr(cumsum(fliplr(counts.tp),2));
pred=fliplr(cumsum(fliplr(counts.predicted),2));
support=full(double(support(:)));
% The constant multiplier 1+beta^2 has no effect on the maximizer.
b=double(p.beta)^2;
globalScore=sum(tp,1)./max(eps,b*sum(support)+sum(pred,1));
globalCut=counts.grid(find(globalScore==max(globalScore),1,'last'));
score=tp./max(eps,bsxfun(@plus,b*support,pred));
[~,k]=max(fliplr(score),[],2);
local=reshape(counts.grid(end+1-k),[],1);
weight=double(p.shrink)*support./(support+double(p.rareCount));
weight(~any(tp,2))=0;
cuts=globalCut+weight.*(local-globalCut);
end
