function [conf,method,time] = knn_test(X,Y,Xt,model,method) %#ok<INUSD>
%KNN_TEST Average k nearest training responses for each test row.
%   Use the training population mean if k exceeds its size.
start = cputime;
k = method.base.param.k;
validateattributes(k,{'numeric'},{'real','scalar','positive','integer','finite'});
k = min(double(k),size(X,1));
if k==0 && size(Y,1)==0
    % An undersampling layer can discard all rows for an absent label.
    conf = zeros(size(Xt,1),size(Y,2));
else
    conf = mlknn_counts(X,Y,Xt,k,false)/k;
end
time = cputime-start;
end
