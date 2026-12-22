function [acc,precision,recall,f1]=LabelBasedMeasure(test_targets,predict_targets)
%LABELBASEDMEASURE Mean Jaccard, precision, recall and F1 over L rows.
%   Inputs are L-by-N. A zero denominator contributes zero to that mean.
a=mlc_eval_labels(test_targets); b=mlc_eval_labels(predict_targets);
if ~isequal(size(a),size(b))
    error('MLC:EvalSize','Labels and predictions must have equal size.');
end
tp=full(sum(a & b,2));
actual=full(sum(a,2));
predicted=full(sum(b,2));
acc=mean(tp./max(1,actual+predicted-tp));
precision=mean(tp./max(1,predicted));
recall=mean(tp./max(1,actual));
f1=mean(2*tp./max(1,actual+predicted));
end
