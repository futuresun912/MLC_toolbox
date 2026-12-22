function [metrics,pred,columns]=test_companions(mlcRoot,fsdrRoot)
%TEST_COMPANIONS Optional integration checks with the two sibling repositories.
%   Enron uses MLC_toolbox's stored folds. Fit one stable READER ranking
%   per outer training partition and share its first 50 columns.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1, mlcRoot=fullfile(fileparts(root),'MLC_Matlab'); end
if nargin<2, fsdrRoot=fullfile(fileparts(root),'ML-FSDR'); end
before=path; state=rng;
restore=onCleanup(@()reset_session(before,state)); %#ok<NASGU>
addpath(root,mlcRoot,fsdrRoot);
a=load(fullfile(root,'dataset','matfile','enron.mat'));
for file={fullfile(mlcRoot,'data','enron.mat'),fullfile(fsdrRoot,'data','enron.mat')}
    b=load(file{1});
    assert(isequal(a.data,b.data) && isequal(a.target,b.target));
end
o=struct('methods',{{'BR','KernelBR'}},'metrics','core','featureCount',50,...
    'selector',@(A,B)FSDR_select(A,B','reader_stable'),...
    'verbose',false,'storePredictions',true);
[~,~,metrics,s]=mlc_run('enron',o);
columns=cat(2,s.columns{:});
pred=cat(3,s.predictions{:});
p=rmfield(o,'metrics');
p.foldId=s.fold; p.selector=@(X,Y)FSDR_select(X,Y,'reader_stable');
[~,~,~,t]=mlc_benchmark('enron',p);
assert(isequal(columns,cat(2,t.columns{:})));
for j=1:2
    assert(isequal(pred(:,:,j),t.predictions{j}'));
end
fprintf('PASS shared READER columns and %d BR and KernelBR decisions.\n',numel(pred));
% One fixed test partition. Native ranking scores and decisions are distinct.
d=load(fullfile(root,'dataset','matfile','flags.mat'));
part=load(fullfile(root,'dataset','index','5-fold','flags.mat'));
d.indices=double(part.indices(:,1)==1);
methods={'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
o=struct('methods',{methods},'paperRoot',mlcRoot,'storePredictions',true,'verbose',false);
[~,~,~,s]=mlc_run(d,o);
te=d.indices==1;
for i=1:numel(methods)
    H=mlc_paper(methods{i},d.data(~te,:),d.target(:,~te),d.data(te,:));
    assert(isequal(double(s.predictions{i}(te,:)),H'));
end
fprintf('PASS six paper presets against companion implementation.\n');
end

function reset_session(before,state)
path(before); rng(state);
end
