function [model,time] = BR_train(X,Y,method)
%BR_TRAIN Binary relevance on N-by-D features and N-by-L targets.
%   The output is one model per label. The final timing slot records
%   shared work, including the single ridge solve for all labels.
L=size(Y,2);
time=repmat({0},L+1,1);
if strcmpi(method.base.name,'ridge')
    timer=tic;
    W=ridge_system(X,Y,method);
    model=num2cell(W,1).';
    time{end}=toc(timer);
    return
end
model=cell(L,1);
for j=1:L
    [model{j},method,time{j}]=feval([method.base.name '_train'],X,Y(:,j),method);
end
end
