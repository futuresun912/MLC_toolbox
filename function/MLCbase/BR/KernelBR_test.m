function [conf,time,pred]=KernelBR_test(~,~,Xt,model,method)
%KERNELBR_TEST Return continuous scores and calibrated decisions as rows.
timer=tic;
[h,s]=KernelBR_predict(model,Xt,method.param{1}.batchSize);
conf=s'; pred=h';
time=toc(timer);
end
