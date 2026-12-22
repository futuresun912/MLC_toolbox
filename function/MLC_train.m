function [model,time]=MLC_train(X,Y,method)
%MLC_TRAIN Fit a pipeline on N-by-F features and N-by-L responses.
%   method.name lists stages in execution order. Each stage retains its
%   original model layout and timing convention. Use SetALLParams for defaults.
if ~isstruct(method) || ~isscalar(method) || ~isfield(method,'name') || ...
        ~iscell(method.name) || isempty(method.name)
    error('MLCT:Method','Specify method.name as a nonempty cell array.');
end
if ~isfield(method,'count'), method.count=0; end
if size(X,1)~=size(Y,1)
    if size(X,1)==size(Y,2)
        warning('MLCT:Transpose','Transposing labels to N-by-L.');
        Y=Y';
    elseif size(X,2)==size(Y,1)
        warning('MLCT:Transpose','Transposing features to N-by-F.');
        X=X';
    else
        error('MLCT:Rows','Expected one label row per training example.');
    end
end
if isempty(X) || isempty(Y), error('MLCT:Empty','Training arrays cannot be empty.'); end
[model,time]=feval([method.name{1} '_train'],X,Y,method);
end
