function method=SetALLParams(method)
%SETALLPARAMS Populate the defaults for each stage in an ordered pipeline.
if ischar(method.name) || isstring(method.name), method.name=cellstr(method.name); end
if ~iscellstr(method.name) || isempty(method.name) || ~isvector(method.name) %#ok<ISCLSTR>
    error('MLCT:Pipeline','Expected method names in execution order.');
end
if ~isfield(method,'base')
    method.base=struct('name','ridge','param',struct('lambda',.1));
end
method.param=cell(numel(method.name),1);
for i=1:numel(method.name)
    method.param{i}=feval(['Set' method.name{i} 'Parameter'],[]);
end
end
