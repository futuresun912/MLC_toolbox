function [Gauc,Lauc]=AVGauc(Y,Yhat)
%AVGAUC Pooled AUC and mean row AUC for L-by-N labels and predictions.
%   Rows containing only one class do not contribute to the second output.
%   Pass Evaluation N-by-L inputs to avoid sorting the pooled matrix.
%   Rank-sum formula following Ben Hamner's scoreAUC implementation and
%   Hand and Till, Machine Learning 45, 171-186 (2001).
if ~isequal(size(Y),size(Yhat))
    error('MLC:EvalSize','Labels and scores must have equal size.');
end
Gauc=mlc_auc_rows(Y(:),Yhat(:));
if nargout>1, Lauc=mlc_auc_rows(Y',Yhat'); end
end
