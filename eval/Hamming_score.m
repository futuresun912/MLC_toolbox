function score=Hamming_score(Pre_Labels,test_target)
%HAMMING_SCORE Fraction of all label decisions correct. L-by-N inputs.
a=mlc_eval_labels(test_target); b=mlc_eval_labels(Pre_Labels);
if ~isequal(size(a),size(b))
    error('MLC:EvalSize','Labels and predictions must have equal size.');
end
score=1-nnz(a~=b)/numel(a);
end
