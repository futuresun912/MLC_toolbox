function [conf,time,pred]=MLC_test(X,Y,Xt,model,method)
%MLC_TEST Score Nt-by-F rows. Optional output three gives Nt-by-L decisions.
%   KernelBR, BalancedBR and Paper use the fitted decision rule by default. An explicit
%   method.th overrides it. Other estimators default to a strict 0.5 cutoff.
if ~isfield(method,'count'), method.count=0; end
if ~isempty(X) && size(X,1)~=size(Y,1)
    if size(X,1)==size(Y,2), Y=Y';
    elseif size(X,2)==size(Y,1), X=X';
    else, error('MLCT:Rows','Expected one label row per training example.');
    end
end
name=method.name{1};
if nargout>=3 && any(strcmp(name,{'PCA','OPLS'}))
    [conf,time,pred]=feval([name '_test'],X,Y,Xt,model,method);
    return
end
native=any(strcmp(name,{'KernelBR','BalancedBR','Paper'}));
if native && nargout>=3
    [conf,time,pred]=feval([name '_test'],X,Y,Xt,model,method);
else
    [conf,time]=feval([name '_test'],X,Y,Xt,model,method);
end
if nargout<3, return; end
if isfield(method,'th') && ~isempty(method.th)
    pred=Thresholding(conf,method.th,Y);
elseif ~native
    pred=Thresholding(conf,struct('type','SCut','param',.5),Y);
end
end
