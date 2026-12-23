function [rows,Z]=br_joint_sample(p,n,L)
%BR_JOINT_SAMPLE Collect only a bounded subset of the training LOO scores.
rows=[]; Z=[];
if ~isfield(p,'joint') || isempty(p.joint), return; end
o=p.joint;
validateattributes(o,{'struct'},{'scalar'});
for key={'maxContext','maxSets'}
    validateattributes(o.(key{1}),{'numeric'},{'scalar','integer','nonnegative','finite','real'});
end
for key={'adaptive','balanceSupport','guard','auto'}
    if isfield(o,key{1})
        validateattributes(o.(key{1}),{'logical','numeric'},{'scalar','binary'});
    end
end
if isfield(o,'tailSupport')
    validateattributes(o.tailSupport,{'numeric'},{'scalar','integer','nonnegative','finite','real'});
end
if isfield(o,'supportPower')
    validateattributes(o.supportPower,{'numeric'},{'scalar','real','finite','>=',0,'<=',2});
end
if isfield(o,'f1Blend')
    validateattributes(o.f1Blend,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
end
validateattributes(o.ridge,{'numeric'},{'scalar','real','positive','finite'});
validateattributes(o.betas,{'numeric'},{'vector','real','finite','nonempty','positive'});
validateattributes(o.bonuses,{'numeric'},{'vector','real','finite','nonempty','nonnegative'});
validateattributes(o.weights,{'numeric'},{'vector','numel',4,'real','finite','nonnegative'});
if ~any(o.weights) || ~any(o.bonuses==0)
    error('MLCT:Joint','Use a positive objective weight and include zero among the bonuses.');
end
% Limit this buffer to 64 MiB. Very small samples retain BalancedBR.
m=min([n 16384 floor(2^23/L)]);
if m<12, return; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(19,'twister');
rows=randperm(n,m);
Z=zeros(L,m);
end
