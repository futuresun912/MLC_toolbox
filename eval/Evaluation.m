function result = Evaluation(Yt,conf,pred,mode)
%EVALUATION Evaluate N-by-L ground truth, confidence scores and decisions.
%   Evaluation(Yt,conf,pred) returns the 15 original scalar fields. Use
%   Evaluation(Yt,[],pred,'core') for just the four decision metrics.
%   Labels can be 0/1 or -1/+1. The positive class is 1. Hamming and rank
%   are scores (higher is better). Coverage and one-error are minimized.
%   Ranking uses scores before thresholding. See mlc_rank_rows for ties.
%   Label AUC averages only labels having both classes, giving ties half
%   credit. Undefined AUC or rank is NaN if no eligible label or row exists.
if nargin<4, mode='full'; end
mode=validatestring(mode,{'full','core'});
Y=mlc_eval_labels(Yt);
P=mlc_eval_labels(pred);
if ~isequal(size(Y),size(P))
    error('MLC:EvalSize','Labels and predictions must have equal size.');
end
if strcmp(mode,'full')
    r=mlc_rank_rows(conf,Y,5);
    result.top1=r.precision(1);
    result.top3=r.precision(3);
    result.top5=r.precision(5);
    result.dcg1=r.ndcg(1);
    result.dcg3=r.ndcg(3);
    result.dcg5=r.ndcg(5);
    result.auc=mlc_auc_rows(Y,conf);
end
miss=Y~=P;
result.exact=1-nnz(any(miss,2))/size(Y,1);
result.hamming=1-nnz(miss)/numel(Y);
clear miss
tp=full(sum(Y & P,1));
total=full(sum(Y,1)+sum(P,1));
result.macroF1=mean(2*tp./max(1,total));
result.microF1=2*sum(tp)/max(1,sum(total));
if strcmp(mode,'full')
    result.cov=r.cov;
    result.pre=r.pre;
    result.rank=r.rank;
    result.one=r.one;
end
end
