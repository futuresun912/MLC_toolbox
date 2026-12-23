function benchmark_guard_time(out,names,auto)
%BENCHMARK_GUARD_TIME Compare SetGCV and GuardGCV on trial 1, fold 1.
%   Pass true as argument 3 for GuardGCV vs AutoGCV.
%   Use one BLAS thread. Alternate execution order within each dataset.
%   The runner excludes data loading and evaluation from fit and test.
if nargin<3, auto=false; end
if nargin<2 || isempty(names)
    names={'flags','emotions','image','CAL500','scene','yeast',...
           'medical','enron','rcv1s1','corel5k','tmc2007'};
end
if ischar(names) || isstring(names), names=cellstr(names); end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(root,fullfile(root,'function','util'));
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
if auto
    methods={'GuardGCV','AutoGCV'};
    columns='guard_train,guard_test,auto_train,auto_test';
else
    methods={'SetGCV','GuardGCV'};
    columns='set_train,set_test,guard_train,guard_test';
end
fprintf(f,'dataset,repeat,first,n_scores,%s,max_score_change\n',columns);
opts=struct('storeScores',true,'verbose',false,'metrics','core');
for i=0:numel(names)
    if i==0, name='flags'; else, name=names{i}; end
    [X,Y,ids]=read_Data(name,5);
    te=ids(:,1)==1;
    data=struct('data',X,'target',Y,'indices',te);
    for r=1:(1+3*(i>0))
        order=1+mod((0:1)+i+r,2);
        opts.methods=methods(order);
        [~,~,~,info]=mlc_run(data,opts);
        err=abs(info.scores{1}(te,:)-info.scores{2}(te,:));
        assert(all(err(:)==0),'The paired classifiers returned different continuous scores.');
        if i>0
            times=[info.trainSeconds;info.testSeconds];
            fprintf(f,'%s,%d,%s,%d',name,r,opts.methods{1},numel(err));
            fprintf(f,',%.17g',[reshape(times(:,order),1,[]) max(err(:))]);
            fprintf(f,'\n');
        end
        clear info
    end
    clear X Y data
end
end
