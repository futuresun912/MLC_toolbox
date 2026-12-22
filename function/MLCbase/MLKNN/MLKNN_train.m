function [model,time] = MLKNN_train(X,Y,method)
%MLKNN_TRAIN Multi-label nearest neighbors on N-by-F data and N-by-L labels.
%   type 1 learns Zhang and Zhou's ML-kNN probabilities from each training
%   row's k nearest OTHER rows. The model keeps the original four cells
%   {Prior, PriorN, Cond, CondN}. Type 2 averages the neighbors at prediction.
%   M.-L. Zhang and Z.-H. Zhou, Pattern Recognition 40 (2007), 2038-2048.
start = cputime;
p = method.param{1};
validateattributes(p.numk,{'numeric'},{'real','scalar','integer','positive','finite'});
validateattributes(p.type,{'numeric'},{'real','scalar','integer','>=',1,'<=',2});
if p.type==1
    validateattributes(p.smooth,{'numeric'},{'scalar','real','finite','nonnegative'});
    s = double(p.smooth);
    n = size(X,1);
    k = min(double(p.numk),n-1);
    values = nonzeros(Y);
    if any(values~=-1 & values~=1)
        error('MLKNN:Labels','Type 1 expects 0/1 or -1/+1 labels.');
    end
    [pos,neg] = mlknn_counts(X,Y==1,[],k,true);
    prior = (s+sum(pos,2))/(2*s+n);
    model = {prior;1-prior;conditional(pos,s);conditional(neg,s)};
else
    model = '';
end
time = cputime-start;
end

function P = conditional(count,s)
count = count+s;
% When smoothing is zero, unseen classes have zero prior. Give their
% otherwise undefined conditional distribution a finite uniform value.
count(~any(count,2),:) = 1;
P = bsxfun(@rdivide,count,sum(count,2));
end
