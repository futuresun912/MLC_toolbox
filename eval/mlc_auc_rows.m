function score=mlc_auc_rows(labels,scores)
%MLC_AUC_ROWS Mean binary ROC AUC over columns with both classes present.
%   Input has one observation per row. Sorting one bounded block at a time
%   avoids constructing a dense positive-by-negative comparison matrix.
labels=mlc_eval_labels(labels);
validateattributes(scores,{'numeric','logical'},{'2d','real','nonempty'});
if ~isequal(size(scores),size(labels))
    error('MLC:EvalSize','Labels and scores must have equal size.');
end
[n,L]=size(labels); step=max(1,floor(2^18/n));
compact=issparse(scores) && issparse(labels) && ...
    nnz(scores)+nnz(labels)<numel(scores)/20;
if compact
    events=full(sum(scores~=0,1)+sum(labels,1));
    step=max(1,floor(2^18/max([1 events])));
end
total=0; used=0;
for first=1:step:L
    ix=first:min(first+step-1,L);
    if compact
        loss=mlc_sparse_ranks(scores(:,ix),labels(:,ix));
        p=full(sum(labels(:,ix),1))'; valid=p>0 & p<n;
        pairs=p(valid).*(n-p(valid));
        total=total+sum((pairs-loss(valid))./pairs);
        used=used+nnz(valid);
        continue
    end
    block=full(scores(:,ix));
    if any(~isfinite(block(:)))
        error('MLC:Score','Every score must be finite.');
    end
    y=full(labels(:,ix)); p=sum(y,1); valid=p>0 & p<n;
    if ~any(valid), continue; end
    p=p(valid); y=y(:,valid);
    [s,order]=sort(block(:,valid),1,'ascend');
    hit=y(bsxfun(@plus,order,n*(0:numel(p)-1)));
    distinct=s(1:end-1,:)~=s(2:end,:);
    if all(distinct(:))
        positiveRanks=(1:n)*double(hit);
    else
        % Mid-ranks give a tied positive-negative pair half credit.
        edge=true(1,numel(p));
        left=cummax(bsxfun(@times,(1:n)',[edge; distinct]),1);
        reverse=cummax(bsxfun(@times,(1:n)',[edge; flipud(distinct)]),1);
        mid=(left+(n+1)-flipud(reverse))/2;
        positiveRanks=sum(hit.*mid,1);
    end
    total=total+sum((positiveRanks-p.*(p+1)/2)./(p.*(n-p)));
    used=used+numel(p);
end
if used, score=total/used; else, score=NaN; end
end
