function p=SetKernelBRParameter(~)
%SETKERNELBRPARAMETER Nonlinear multi-output ridge with training-only calibration.
p=struct('maxCenters',768,'lambda',.18,'batchSize',1024);
end
