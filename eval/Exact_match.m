function score=Exact_match(Pre_Labels,test_target)
%EXACT_MATCH Fraction of examples with all labels correct. L-by-N inputs.
a=mlc_eval_labels(test_target); b=mlc_eval_labels(Pre_Labels);
if ~isequal(size(a),size(b))
    error('MLC:EvalSize','Labels and predictions must have equal size.');
end
score=1-nnz(any(a~=b,1))/size(a,2);
end
