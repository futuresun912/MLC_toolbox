function [mu,se,values,info]=mlc_run(dataset,opts)
%MLC_RUN Compare pipelines on identical, complete outer folds.
%   [mu,se,V,info]=mlc_run('enron',struct('methods',{{'BR','KernelBR'}}))
%   V is metrics x splits x methods. Row 1 is wall time for fit + predict
%   including decision rules. See info.metrics for the remaining row names.
%   A custom dataset is struct('data',X,'target',Y','indices',foldId)
%   with X N-by-D, Y N-by-L and one column of fold IDs per trial.
%   A logical test mask or a 0/1 vector specifies a single holdout.
%   Use opts.foldId on a named dataset to replay info.fold without
%   loading the feature matrix by hand. Fixed partitions are protected.
%   Use opts.metrics='core' for only exact, Hamming score, macro and micro F1.
%   'JointBR' fits label context and tunes decisions. 'JointGCV' also
%   chooses the ridge penalty. 'AdaptiveGCV' adjusts correction strength
%   and rare-label decisions. See info.decision for per-split details.
%   'F1GCV' keeps JointGCV scores and refines common and rare cutoffs.
%   'SetGCV' balances over- and under-predicted common labels after F1GCV.
%   'GuardGCV' adds precision, rare-label and set-size checks to SetGCV.
%   'AutoGCV' validates common-label policies and checks rare precision.
%   'GCVBR' selects a ridge penalty on each training partition. See
%   info.penalty and info.gcv for the selected values and search details.
%   Results use stored trial 1 unless overridden. Output storage is opt-in.
if nargin<1, dataset='flags'; end
if nargin<2, opts=struct(); end
o=options(opts);
root=fileparts(mfilename('fullpath'));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
% Keep third-party demos and binaries off the default search path.
f=fullfile(root,'function');
dirs=strsplit(genpath(f),pathsep);
dirs=dirs(~cellfun('isempty',dirs) & ~contains_folder(dirs,fullfile(f,'OutSource')));
addpath(dirs{:},fullfile(root,'eval'),fullfile(f,'OutSource','litekmeans'));
if ~strcmp(which('Evaluation'),fullfile(root,'eval','Evaluation.m'))
    error('MLCT:Path','Another Evaluation.m takes precedence. Change the working directory.');
end
if isstruct(dataset)
    if ~isscalar(dataset) || ~all(isfield(dataset,{'data','target','indices'})) || ...
            ~isempty(o.splitSeed) || ~isempty(o.foldId)
        error('MLCT:Input','Supply data, target and indices together without splitSeed or foldId.');
    end
    X=dataset.data; target=dataset.target; ids=dataset.indices; source='supplied';
    validateattributes(X,{'numeric','logical'},{'2d','real','nonempty'});
    if any(~isfinite(nonzeros_if_sparse(X)))
        error('MLCT:Data','Features must be finite.');
    end
    validateattributes(target,{'numeric','logical'},{'2d','real','nonempty','ncols',size(X,1)});
    nz=nnz(target); positives=nnz(target==1);
    if nz~=positives && (nz~=numel(target) || nz~=positives+nnz(target==-1))
        error('MLCT:Target','Expected 0/1 or -1/+1 targets.');
    end
else
    if ~isempty(o.foldId) && ~isempty(o.splitSeed)
        error('MLCT:Split','Choose foldId or splitSeed, not both.');
    end
    [X,target,ids,source]=read_Data(dataset,o.folds,o.splitSeed);
    if ~isempty(o.foldId)
        if strcmp(source,'fixed') && (~isvector(o.foldId) || ~isequal(o.foldId(:),ids))
            error('MLCT:Fixed','Cannot override a predefined train/test split.');
        end
        ids=o.foldId; source='supplied';
    end
end
if strcmp(source,'supplied')
    if isvector(ids), ids=ids(:); end
    if islogical(ids), ids=double(ids); end
    validateattributes(ids,{'numeric'},{'2d','nonempty','real','finite','nonnegative','integer','nrows',size(X,1)});
    ids=full(double(ids));
    active=unique(ids(:,1));
    if isequal(active,[0;1])
        source='fixed';
        if size(ids,2)~=1, error('MLCT:Split','Use one predefined test partition.'); end
    else
        if numel(active)<2 || ~isequal(active,(1:numel(active))') || ...
                (isfield(opts,'folds') && o.folds~=numel(active))
            error('MLCT:Split','Expected consecutive fold IDs starting at one.');
        end
        for i=2:size(ids,2)
            if ~isequal(unique(ids(:,i)),active), error('MLCT:Split','Inconsistent trial IDs.'); end
        end
    end
end
if max(o.trials)>size(ids,2), error('MLCT:Trials','Requested an unavailable trial.'); end
if ~isempty(o.featureCount) && o.featureCount>size(X,2)
    error('MLCT:Budget','featureCount exceeds the input width.');
end
Y=double(target'>0); clear target
ids=ids(:,o.trials);
K=max(ids(:,1)); B=K*numel(o.trials); M=numel(o.methods);
names={'exact','hamming','macroF1','microF1'};
if strcmp(o.metrics,'full')
    names=[names {'top1','top3','top5','dcg1','dcg3','dcg5','auc','cov','pre','rank','one'}];
end
values=zeros(1+numel(names),B,M);
info.metrics=[{'seconds'} names]; info.methods=cell(1,M);
info.trials=o.trials; info.fold=ids; info.source=source;
info.seed=zeros(1,B); info.trainSeconds=zeros(B,M); info.testSeconds=zeros(B,M);
info.evalSeconds=zeros(B,M);
info.penalty=nan(B,M); info.gcv=cell(B,M); info.decision=cell(B,M);
info.columns=cell(1,B); info.selectionSeconds=zeros(1,B);
pipelines=cell(1,M);
for i=1:M
    [pipelines{i},info.methods{i}]=configure(o.methods{i},o.paperRoot);
    for r=1:numel(o.trials)
        if o.storePredictions, info.predictions{i,r}=false(size(Y)); end
        if o.storeScores, info.scores{i,r}=nan(size(Y)); end
    end
end
for r=1:numel(o.trials)
    for k=1:K
        b=(r-1)*K+k;
        te=ids(:,r)==k;
        A=X(~te,:); C=Y(~te,:); T=X(te,:); Z=Y(te,:);
        info.seed(b)=mod(o.seed+1009*k+65537*(o.trials(r)-1),2^32);
        if ~isempty(o.selector)
            rng(info.seed(b),'twister');
            timer=tic;
            order=o.selector(A,C);
            validateattributes(order,{'numeric'},{'real','integer','vector','numel',size(A,2)});
            order=full(double(order(:)));
            if ~isequal(sort(order),(1:size(A,2))')
                error('MLCT:Order','The selector must return a permutation of all original columns.');
            end
            cols=order(1:o.featureCount); info.columns{b}=cols;
            A=A(:,cols); T=T(:,cols);
            info.selectionSeconds(b)=toc(timer);
        end
        for i=1:M
            rng(info.seed(b),'twister');
            method=pipelines{i};
            timer=tic; m=MLC_train(A,C,method);
            info.trainSeconds(b,i)=toc(timer);
            if numel(method.name)==1 && any(strcmp(method.name{1},{'BalancedBR','KernelBR'}))
                info.penalty(b,i)=m.lambda;
                if isfield(m,'gcv'), info.gcv{b,i}=m.gcv; end
                if isfield(m,'decision'), info.decision{b,i}=m.decision; end
            end
            timer=tic; [s,~,h]=MLC_test(A,C,T,m,method);
            info.testSeconds(b,i)=toc(timer);
            if ~isequal(size(s),size(Z)) || any(~isfinite(nonzeros_if_sparse(s))) || ...
                    ~isequal(size(h),size(Z)) || any(h(:)~=0 & h(:)~=1)
                error('MLCT:Output','Invalid scores or predictions from %s.',info.methods{i});
            end
            timer=tic; result=Evaluation(Z,s,h,o.metrics);
            info.evalSeconds(b,i)=toc(timer);
            values(1,b,i)=info.trainSeconds(b,i)+info.testSeconds(b,i);
            for j=1:numel(names), values(1+j,b,i)=result.(names{j}); end
            if o.storePredictions, info.predictions{i,r}(te,:)=logical(h); end
            if o.storeScores, info.scores{i,r}(te,:)=s; end
            clear m s h
        end
    end
end
mu=reshape(mean(values,2),[],M);
se=reshape(std(values,0,2),[],M)/sqrt(B);
if B==1, se(:)=NaN; end
if o.verbose
    fprintf('Method                  Seconds     Exact   Hamming   MacroF1   MicroF1\n');
    for i=1:M, fprintf('%-22s %8.4f %9.5f %9.5f %9.5f %9.5f\n',info.methods{i},mu(1:5,i)); end
end
end

function o=options(user)
o=struct('folds',5,'trials',1,'seed',17,'splitSeed',[],'foldId',[],'metrics','full',...
    'methods',{{'BR','KernelBR'}},'verbose',true,'storePredictions',false,...
    'storeScores',false,'selector',[],'featureCount',[],'paperRoot','');
if ~isstruct(user) || ~isscalar(user), error('MLCT:Options','Expected a scalar options struct.'); end
for key=fieldnames(user)'
    f=key{1};
    if ~isfield(o,f), error('MLCT:Options','Unknown option %s.',f); end
    o.(f)=user.(f);
end
if ischar(o.methods) || isstring(o.methods), o.methods=cellstr(o.methods); end
if ~iscell(o.methods) || isempty(o.methods) || ~isvector(o.methods)
    error('MLCT:Methods','Provide method names, pipelines or method structs in a cell array.');
end
validateattributes(o.seed,{'numeric'},{'real','integer','scalar','nonnegative','<',2^32});
o.seed=double(o.seed);
validateattributes(o.folds,{'numeric'},{'real','integer','finite','scalar','>=',2});
validateattributes(o.trials,{'numeric'},{'vector','real','finite','integer','positive','nonempty'});
o.trials=reshape(double(o.trials),1,[]);
if numel(unique(o.trials))~=numel(o.trials), error('MLCT:Trials','Duplicate trial.'); end
o.metrics=validatestring(o.metrics,{'core','full'});
if ~isempty(o.selector) || ~isempty(o.featureCount)
    if ~isa(o.selector,'function_handle'), error('MLCT:Selector','Specify a ranking callback.'); end
    validateattributes(o.featureCount,{'numeric'},{'scalar','integer','finite','real','positive'});
end
for f={'storePredictions','storeScores','verbose'}
    validateattributes(o.(f{1}),{'numeric','logical'},{'scalar','binary'});
end
end

function [m,name]=configure(item,paperRoot)
if iscellstr(item) && isscalar(item), item=item{1}; end %#ok<ISCLSTR>
if (ischar(item) || (isstring(item) && isscalar(item))) && ...
        any(strcmp(item,{'GCVBR','JointBR','JointGCV','AdaptiveGCV','F1GCV','SetGCV','GuardGCV','AutoGCV'}))
    name=char(item);
    m=SetALLParams(struct('name',{{'BalancedBR'}}));
    if ~strcmp(name,'JointBR')
        m.param{1}.penaltyScales=[1 .25 .5 2 4 8];
        m.param{1}.shrink=.75;
    end
    if strcmp(name,'GCVBR')
        m.param{1}.beta=.9;
    else
        auto=strcmp(name,'AutoGCV');
        guard=auto || strcmp(name,'GuardGCV');
        balance=guard || strcmp(name,'SetGCV');
        refine=balance || strcmp(name,'F1GCV');
        joint=br_joint_options(refine || strcmp(name,'AdaptiveGCV'));
        if refine
            joint.adaptive=false;
            joint.f1Blend=.25;
            if balance
                joint.weights=[2 1 2 4];
                joint.balanceSupport=true;
                joint.guard=guard;
                joint.auto=auto;
            end
        end
        m.param{1}.joint=joint;
    end
    return
end
if isstruct(item)
    m=item;
    if ~isfield(m,'param'), m=SetALLParams(m); end
else
    if isstring(item), item=cellstr(item); end
    if ischar(item), item={item}; end
    if ~iscellstr(item) || isempty(item), error('MLCT:Methods','Expected method names.'); end %#ok<ISCLSTR>
    if numel(item)==1 && any(strcmp(item{1},{'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'}))
        m.name={'Paper'}; m.param={struct('name',item{1},'root',paperRoot)};
    else
        m=SetALLParams(struct('name',{item}));
    end
end
% Native terminal classifiers do not forward trailing stages. Reject such
% pipelines instead of reporting scores for a method that never ran.
for i=1:numel(m.name)-1
    stage=m.name{i};
    if any(strcmp(stage,{'BR','KernelBR','BalancedBR','MLKNN','rCC','Paper'}))
        error('MLCT:Pipeline','%s must be the last stage. List separate methods in the outer cell array.',stage);
    end
    if ~any(strcmp(stage,{'PCA','OPLS','MLCC','CBMLC','CLMLC','ECC'}))
        break % Other legacy wrappers manage their own stage structure.
    end
end
if ~isfield(m,'base'), m.base=struct('name','ridge','param',struct('lambda',.1)); end
name=strjoin(m.name,'+');
if strcmp(name,'Paper'), name=m.param{1}.name; end
end

function hit=contains_folder(dirs,folder)
hit=strcmp(dirs,folder) | strncmp(dirs,[folder filesep],numel(folder)+1);
end

function reset_session(saved,state)
path(saved); rng(state);
end

function v=nonzeros_if_sparse(X)
if issparse(X), v=nonzeros(X); else, v=X(:); end
end
