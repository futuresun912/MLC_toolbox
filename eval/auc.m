function score=auc(category,posterior)
%AUC Binary ROC AUC with half credit for tied positive-negative pairs.
%   Accepts row or column vectors and returns NaN for a constant class.
%   Rank-sum formula following Ben Hamner's scoreAUC implementation and
%   Hand and Till, Machine Learning 45, 171-186 (2001).
if ~isvector(category) || ~isvector(posterior)
    error('MLC:EvalSize','Expected vectors of labels and scores.');
end
score=mlc_auc_rows(category(:),posterior(:));
end
