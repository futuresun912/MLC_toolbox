function [model,time]=OPLS_train(X,Y,method)
%OPLS_TRAIN Learn a training-only projection, then fit the next stage.
if numel(method.name)<2, error('MLCT:Pipeline','OPLS requires a downstream method.'); end
timer=tic;
[Z,U]=mlct_projection(X,Y,method.param{1},true);
model=cell(2,1); model{2}=U;
time=cell(2,1); time{2}=toc(timer);
[model{1},time{1}]=MLC_train(Z,Y,Popmethod(method));
end
