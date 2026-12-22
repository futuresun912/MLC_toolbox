function [model,time] = rCC_train(X,Y,method)
%RCC_TRAIN Random first-order classifier chain. X and Y share rows.
%   Each non-root label adds only the preceding true label as a feature.
%   The final model cell stores the random order, as in the original API.
%   See Read et al., Classifier chains for multi-label classification (2011).
L=size(Y,2); timer=tic;
order=randperm(L);
model=cell(L+1,1); model{end}=order;
time=repmat({0},L+1,1);
if strcmpi(method.base.name,'ridge') && L>0
    [W,parent]=ridge_system(X,Y,method,order);
    model(1:L)=num2cell([W;parent],1).';
    model{order(1)}=W(:,order(1));
    time{end}=toc(timer);
    return
end
time{end}=toc(timer);
for k=1:L
    j=order(k);
    A=X;
    if k>1, A=[X Y(:,order(k-1))]; end
    [model{j},~,time{j}]=feval([method.base.name '_train'],A,Y(:,j),method);
end
end
