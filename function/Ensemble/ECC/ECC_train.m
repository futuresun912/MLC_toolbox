function [model,time] = ECC_train(X,Y,method)
%ECC_TRAIN Fit an ensemble of random first-order classifier chains.
%   method.param{1}.numM is the number of members. numN and numF select
%   rows and columns without replacement, by count or fraction (0,1).
%   The model stores M chains followed by M row and M column index sets.
%   See Read et al., Classifier chains for multi-label classification (2011).
p=method.param{1};
validateattributes(p.numM,{'numeric'},{'scalar','real','integer','positive','finite'});
m=double(p.numM);
nr=sample_count(p,'numN',size(X,1));
nf=sample_count(p,'numF',size(X,2));
chain=ecc_chain(method);
model=cell(3*m,1); time=cell(m+1,1); time{end}=0;
for i=1:m
    timer=tic;
    rows=randperm(size(X,1),nr);
    cols=randperm(size(X,2),nf);
    model{i+m}=rows; model{i+2*m}=cols;
    Z=Y(rows,:); active=any(Z,1);
    A=X(rows,cols); Z=Z(:,active);
    time{end}=time{end}+toc(timer);
    [model{i},time{i}]=rCC_train(A,Z,chain);
end
end

function n=sample_count(p,name,limit)
if ~isfield(p,name), n=limit; return; end
v=p.(name);
if ischar(v) || (isstring(v) && isscalar(v))
    % Accept the legacy defaults and common multipliers without eval.
    s=regexprep(char(v),'\s+','');
    if strcmp(s,name), n=limit; return; end
    parts=strsplit(s,'*');
    if numel(parts)==2 && sum(strcmp(parts,name))==1
        v=ceil(limit*str2double(parts{~strcmp(parts,name)}));
    else
        v=str2double(s);
    end
end
validateattributes(v,{'numeric'},{'scalar','real','positive','finite'});
v=double(v);
if v<1, v=ceil(limit*v); end
if v~=floor(v), error('MLC:ECCCount','Use an integer count or a fraction below one.'); end
n=min(v,limit);
end
