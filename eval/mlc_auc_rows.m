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
    % At a tie, assign every positive the average of its group's first
    % and last ranks. Use column-major group boundaries across the block.
    tied=s(1:end-1,:)==s(2:end,:);
    if ~any(tied(:))
        positiveRanks=(1:n)*double(hit);
    else
        [hi,lo]=mlc_tie_bounds(tied,hit);
        [~,j]=find(hit);
        mid=(lo+hi)/2-n*(j-1);
        positiveRanks=accumarray(j,mid,[numel(p) 1])';
    end
    total=total+sum((positiveRanks-p.*(p+1)/2)./(p.*(n-p)));
    used=used+numel(p);
end
if used, score=total/used; else, score=NaN; end
end
