function [data,target,indices,source] = read_Data(dataname,numCV,seed)
%READ_DATA Read packaged features (N x D), labels (L x N) and trial IDs.
%   [X,Y,ids,source]=read_Data('enron',5) uses stored splits when present.
%   Supply a seed to generate ten balanced splits without changing rng.
%   Unindexed datasets use seed 17. Image always uses its official split
%   (one column, 0 for training rows and 1 for test rows).
if nargin<2, numCV=5; end
custom=nargin>=3 && ~isempty(seed);
if isstring(dataname) && isscalar(dataname), dataname=char(dataname); end
if ~ischar(dataname) || size(dataname,1)~=1 || isempty(regexp(dataname,'^[a-zA-Z0-9_-]+$','once'))
    error('MLCT:Dataset','Expected a dataset name without a path or extension.');
end
validateattributes(numCV,{'numeric'},{'real','scalar','integer','finite','>=',2});
numCV=double(numCV);
root=fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'dataset');
file=fullfile(root,'matfile',[dataname '.mat']);
if ~isfile(file), error('MLCT:Dataset','No packaged dataset named %s.',dataname); end
d=load(file);
if all(isfield(d,{'train_data','train_target','test_data','test_target'}))
    if custom, error('MLCT:Fixed','Cannot regenerate a predefined train/test split.'); end
    data=[d.train_data;d.test_data];
    target=[d.train_target d.test_target];
    indices=[zeros(size(d.train_data,1),1);ones(size(d.test_data,1),1)];
    source='fixed';
else
    data=d.data; target=d.target;
    n=size(data,1);
    if numCV>n, error('MLCT:Folds','More folds than samples.'); end
    if strcmp(dataname,'corel5k-sparse'), dataname='corel5k'; end
    f=fullfile(root,'index',[num2str(numCV) '-fold'],[dataname '.mat']);
    if ~custom && isfile(f)
        z=load(f,'indices'); indices=double(z.indices);
        source='stored';
    else
        if ~custom, seed=17; end
        validateattributes(seed,{'numeric'},{'real','scalar','integer','nonnegative','<',2^32});
        state=rng;
        restore=onCleanup(@()rng(state)); %#ok<NASGU>
        rng(double(seed),'twister');
        indices=zeros(n,10);
        for i=1:10, indices(randperm(n),i)=mod(0:n-1,numCV)+1; end
        source=sprintf('seed-%d',seed);
    end
    if size(indices,1)~=n || isempty(indices), error('MLCT:Folds','Invalid index file.'); end
    for i=1:size(indices,2)
        if ~isequal(unique(indices(:,i)),(1:numCV)')
            error('MLCT:Folds','Incomplete or invalid fold IDs.');
        end
    end
end
validateattributes(data,{'numeric','logical'},{'2d','real','nonempty'});
if any(~isfinite(nonzeros_if_sparse(data))), error('MLCT:Data','Features must be finite.'); end
validateattributes(target,{'numeric','logical'},{'2d','real','nonempty','ncols',size(data,1)});
nz=nnz(target); positives=nnz(target==1);
if nz~=positives && (nz~=numel(target) || nz~=positives+nnz(target==-1))
    error('MLCT:Labels','Expected 0/1 or -1/+1 labels.');
end
target=double(target>0);
end

function v=nonzeros_if_sparse(X)
if issparse(X), v=nonzeros(X); else, v=X(:); end
end
