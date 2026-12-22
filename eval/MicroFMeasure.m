function f=MicroFMeasure(test_targets,predict_targets)
%MICROFMEASURE Pooled F1 with zero for no positive truth or prediction.
a=mlc_eval_labels(test_targets); b=mlc_eval_labels(predict_targets);
if ~isequal(size(a),size(b))
    error('MLC:EvalSize','Labels and predictions must have equal size.');
end
f=2*nnz(a & b)/max(1,nnz(a)+nnz(b));
end
