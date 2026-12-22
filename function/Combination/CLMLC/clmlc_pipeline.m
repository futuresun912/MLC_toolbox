function pipeline=clmlc_pipeline(method)
%CLMLC_PIPELINE Use exactly the same stages at training and prediction.
p=method.param{1};
projection=SetOPLSParameter([]);
projection.dim=p.dim;
if isfield(p,'gamma'), projection.gamma=p.gamma; end
local=SetCBMLCParameter([]);
local.ClsMethod=p.ClsMethod; local.numCls=p.numCls;
if isfield(p,'SCtype'), local.SCtype=p.SCtype; end
if isfield(p,'mxPts'), local.mxPts=p.mxPts; end
if isfield(p,'sim'), local.sim=p.sim; end
% CLMLC similarity compares labels. The optional instance graph needs
% one vertex per training row, even if the old default was 'CLMLC'.
if ~isfield(local,'sim') || ~isfield(local.sim,'type') || strcmpi(local.sim.type,'CLMLC')
    local.sim.type='Ins-nn';
end
meta=SetMLCCParameter([]);
meta.numCls=p.numMeta;
if isfield(p,'th'), meta.th=p.th; end
pipeline=method;
if numel(method.name)==1
    method.name{2}='BR'; method.param{2}='';
end
pipeline.name=[{'OPLS';'CBMLC';'MLCC'};reshape(method.name(2:end),[],1)];
pipeline.param=[{projection;local;meta};reshape(method.param(2:end),[],1)];
end
