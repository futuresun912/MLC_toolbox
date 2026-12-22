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
for first=1:step:n
    ix=first:min(first+step-1,n); m=numel(ix);
    block=full(scores(ix,:));
    if any(~isfinite(block(:)))
        error('MLC:Score','Every score must be finite.');
    end
    [s,order]=sort(block,2,'descend');
    z=full(labels(ix,:));
    hit=z(bsxfun(@plus,(1:m)',(order-1)*m));
    seen=cumsum(hit,2);
    count=seen(:,end);
    hits=hits+sum(seen(:,pos),1);
    gainAt=cumsum(bsxfun(@times,hit(:,pos),weight),2);
    denom=reshape(ideal(max(1,bsxfun(@min,count,pos))),m,t);
    gain=gain+sum(gainAt./denom,1);
    ap=ap+sum(sum(bsxfun(@rdivide,hit.*seen,1:L),2)./max(1,count));
    last=max(bsxfun(@times,hit,1:L),[],2);
    cov=cov+sum(max(0,last-1));
    % At each negative, count positives preceding the entire tie group.
    % The count is monotone, so cummax fills all tied positions in a row.
    valid=count>0 & count<L;
    if any(valid)
        prior=seen-hit;
        prior(:,2:end)=prior(:,2:end).*(s(:,1:end-1)~=s(:,2:end));
        better=sum(cummax(prior,2).*(~hit),2);
        pairs=pairs+sum(better(valid)./(count(valid).*(L-count(valid))));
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
