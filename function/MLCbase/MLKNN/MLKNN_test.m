function [conf,time] = MLKNN_test(X,Y,Xt,model,method)
%MLKNN_TEST Return Nt-by-L posteriors (type 1) or neighbor means (type 2).
%   X and Y must contain the training rows in their original order. Equal
%   distances favor earlier training rows, including duplicate examples.
start = cputime;
p = method.param{1};
validateattributes(p.numk,{'numeric'},{'real','scalar','integer','positive','finite'});
n = size(X,1);
switch p.type
    case 1
        L = size(Y,2);
        k = size(model{3},2)-1;
        % The learned table stores the effective k. Old versions allowed
        % k=n during training, so keep those saved models usable as well.
        if k~=min(double(p.numk),n-1) && k~=min(double(p.numk),n)
            error('MLKNN:Model','The training and prediction neighborhood sizes differ.');
        end
        counts = mlknn_counts(X,Y==1,Xt,k,false);
        positive = bsxfun(@times,model{1},model{3});
        total = positive+bsxfun(@times,model{2},model{4});
        % Use the prior where neither class assigned mass to the count.
        lookup = repmat(model{1},1,k+1);
        valid = total>0;
        lookup(valid) = positive(valid)./total(valid);
        slots = bsxfun(@plus,1:L,L*counts);
        conf = reshape(lookup(slots),size(counts));
    case 2
        k = min(n,double(p.numk));
        conf = mlknn_counts(X,Y,Xt,k,false)/k;
    otherwise
        error('MLKNN:Type','Choose type 1 for ML-kNN or 2 for neighbor means.');
end
time = cputime-start;
end
