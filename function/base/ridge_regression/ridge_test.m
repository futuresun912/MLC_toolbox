function [conf,method,time] = ridge_test(~,~,Xt,model,method)
%RIDGE_TEST Score one or more targets without appending a column of ones.
%   Scores are unbounded regression outputs, with one row per test case.
timer=tic;
if size(Xt,2)+1~=size(model,1)
    error('MLC:RidgeSize','The test design does not match the ridge weights.');
end
conf=bsxfun(@plus,double(Xt)*model(2:end,:),model(1,:));
time=toc(timer);
end
