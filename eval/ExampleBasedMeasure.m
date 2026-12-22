function [acc,precision,recall,f1]=ExampleBasedMeasure(test_targets,predict_targets)
%EXAMPLEBASEDMEASURE Mean Jaccard, precision, recall and F1 over N columns.
%   Inputs are L-by-N. A zero denominator contributes zero to that mean.
[acc,precision,recall,f1]=LabelBasedMeasure(test_targets',predict_targets');
end
