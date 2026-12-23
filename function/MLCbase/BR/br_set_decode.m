function [H,cache,use]=br_set_decode(S,threshold,H,sets,strength,cache)
%BR_SET_DECODE Prefer a frequent label set only if its bonus pays for
%   changing the independent decisions. The loss for flipping one bit is
%   its absolute threshold margin times the label's support weight.
%   Reuse the same pattern products across bonuses for a fixed threshold.
if nargin<6, cache=[]; end
use=[];
if strength==0 || isempty(sets.patterns), return; end
if isempty(cache)
    margin=bsxfun(@times,sets.weight,bsxfun(@minus,S,threshold));
    cache=struct('best',sum(max(0,margin),1),'products',sets.patterns'*margin);
end
values=bsxfun(@plus,cache.products,strength*sets.prior);
[value,idx]=max(values,[],1);
use=value>cache.best;
H(:,use)=sets.patterns(:,idx(use));
end
