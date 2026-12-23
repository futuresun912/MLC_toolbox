function [H,cache,use]=br_set_decode(S,threshold,H,sets,strength,cache)
%BR_SET_DECODE Prefer a frequent label set only if its bonus pays for
%   changing the independent decisions. The loss for flipping one bit is
%   its absolute threshold margin times the label's support weight.
%   A vector of strengths returns one page per bonus for a small grid.
%   A scalar reuses cached pattern products for a fixed threshold.
if nargin<6, cache=[]; end
use=[];
if isscalar(strength) && (strength==0 || isempty(sets.patterns)), return; end
if ~isscalar(strength) && isempty(sets.patterns)
    H=H(:,:,ones(1,numel(strength)));
    return
end
if isempty(cache)
    margin=bsxfun(@times,sets.weight,bsxfun(@minus,S,threshold));
    cache=struct('best',sum(max(0,margin),1),'products',sets.patterns'*margin);
end
if ~isscalar(strength)
    [L,N]=size(H);
    prior=reshape(sets.prior*strength(:)',numel(sets.prior),1,[]);
    [value,idx]=max(cache.products+prior,[],1);
    use=value>cache.best;
    use(:,:,strength==0)=false;
    if isfield(sets,'maxCount')
        use=use & sum(S,1)<=reshape(sets.maxCount(idx),size(idx));
    end
    H=reshape(H(:,:,ones(1,numel(strength))),L,[]);
    H(:,use(:))=sets.patterns(:,idx(use));
    H=reshape(H,L,N,numel(strength));
    return
end
values=bsxfun(@plus,cache.products,strength*sets.prior);
[value,idx]=max(values,[],1);
use=value>cache.best;
% Decline a frequent set when its size falls too far below the count
% estimated from this example's scores. Keep the independent decisions.
if isfield(sets,'maxCount') && any(use)
    use=use & sum(S,1)<=reshape(sets.maxCount(idx),1,[]);
end
H(:,use)=sets.patterns(:,idx(use));
end
