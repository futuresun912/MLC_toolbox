function param=SetCLMLCParameter(~)
%SETCLMLCPARAMETER Local clusters, meta-label groups and OPLS parameters.
param.numCls=20;
param.ClsMethod='litekmeans';
param.numMeta=5;
param.dim=30;
param.gamma=1;
param.sim.type='Ins-nn';
end
