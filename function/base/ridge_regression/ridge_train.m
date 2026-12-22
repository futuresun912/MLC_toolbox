function [model,method,time] = ridge_train(X,Y,method)
%RIDGE_TRAIN Fit one or more targets using a shared regularized design.
%   X is N-by-D, Y is N-by-L. The first row of model holds the penalized
%   intercept. Do not cache an inverse between calls with different X.
timer=tic;
% These two encoders explicitly supply the map for their own penalty.
if isfield(method.base,'invX') && isfield(method,'name') && ~isempty(method.name) && ...
        any(strcmpi(method.name{1},{'CPLST','FaIE'})) && ...
        isequal(size(method.base.invX),[size(X,2)+1 size(X,1)])
    model=method.base.invX*double(Y);
else
    model=ridge_system(X,Y,method);
end
time=toc(timer);
end
