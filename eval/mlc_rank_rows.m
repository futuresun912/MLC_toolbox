function r=mlc_rank_rows(scores,labels,k)
%MLC_RANK_ROWS One stable descending sort for all example ranking measures.
%   N-by-L inputs. Ties use increasing label index for top-k, AP, coverage
%   and one-error. Precision and normalized DCG cap k at L. An empty label
%   set contributes zero to AP, coverage, precision and DCG. Pair ranking
%   requires both classes and gives credit only for a strict correct order.
if nargin<3, k=1; end
validateattributes(k,{'numeric'},{'real','scalar','finite','positive','integer'});
validateattributes(scores,{'numeric','logical'},{'2d','real','nonempty'});
if ~isequal(size(scores),size(labels))
    error('MLC:EvalSize','Labels and scores must have equal size.');
end
labels=mlc_eval_labels(labels);
[n,L]=size(labels);
k=double(k); t=min(k,L); pos=1:t;
weight=1./log2(pos+1); ideal=cumsum(weight);
hits=zeros(1,t); gain=zeros(1,t); ap=0; cov=0; pairs=0; eligible=0;
% Bound sorted workspaces even when both inputs are sparse.
step=max(1,floor(2^18/L));
% Sparse scores and targets need only nonzero events and top-k work.
compact=issparse(scores) && issparse(labels) && ...
    nnz(labels)+nnz(scores)<numel(scores)/20;
if compact
    scores=scores'; labels=labels';
    events=full(sum(scores~=0,1)+sum(labels,1));
    step=max(1,floor(2^18/max([t events])));
end
for first=1:step:n
    ix=first:min(first+step-1,n); m=numel(ix);
    if compact
        z=labels(:,ix); count=full(sum(z,1))';
        [loss,p,j]=mlc_sparse_ranks(scores(:,ix),z);
        if ~any(count), continue; end
        keep=p<=t;
        head=full(sparse(j(keep),p(keep),ones(nnz(keep),1),m,t));
    else
        block=full(scores(ix,:))';
        if any(~isfinite(block(:)))
            error('MLC:Score','Every score must be finite.');
        end
        % Keep the ranked labels of each example contiguous in memory.
        [s,order]=sort(block,1,'descend');
        z=full(labels(ix,:))';
        hit=z(bsxfun(@plus,order,L*(0:m-1)));
        count=sum(hit,1)';
        if ~any(count), continue; end
        head=hit(pos,:)';
        [p,j]=find(hit);
        p=p(:); j=j(:);
    end
    % Only positives contribute to AP and coverage. Positions arrive in
    % rank order, so their within-example ordinals give precision numerators.
    offsets=[0;cumsum(count)];
    ordinal=(1:numel(j))'-offsets(j);
    ap=ap+sum(accumarray(j,ordinal./p,[m 1])./max(1,count));
    last=p(offsets(find(count)+1));
    cov=cov+sum(last-1);
    valid=count>0 & count<L;
    if ~compact && any(valid)
        % Earlier negatives cost p-ordinal. If a positive is followed by
        % an equal score, include negatives through the end of its group.
        tied=s(1:end-1,:)==s(2:end,:);
        if any(any(tied & hit(1:end-1,:)))
            stop=mlc_tie_bounds(tied,hit);
            negatives=cumsum(~hit(:));
            previous=L*(j-1)-offsets(j);
            lost=negatives(stop)-previous;
        else
            lost=p-ordinal;
        end
        loss=accumarray(j,lost,[m 1]);
    end
    hits=hits+cumsum(sum(head,1));
    gainAt=cumsum(bsxfun(@times,head,weight),2);
    denom=reshape(ideal(max(1,bsxfun(@min,count,pos))),m,t);
    gain=gain+sum(gainAt./denom,1);
    if any(valid)
        possible=count(valid).*(L-count(valid));
        pairs=pairs+sum((possible-loss(valid))./possible);
        eligible=eligible+nnz(valid);
    end
end
precision=hits./(pos*n);
idx=min(1:k,L);
r.precision=reshape(precision(idx),[],1);
r.ndcg=reshape(gain(idx)/n,[],1);
r.cov=cov/n;
r.pre=ap/n;
if eligible, r.rank=pairs/eligible; else, r.rank=NaN; end
r.one=1-r.precision(1);
end
