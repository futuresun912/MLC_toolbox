function [model,time]=KernelBR_train(X,Y,method)
%KERNELBR_TRAIN Adapt the MLC_Matlab kernel model to N-by-L responses.
p=method.param{1};
timer=tic;
model=KernelBR_fit(X,Y',p.maxCenters,p.lambda);
time=toc(timer);
end
