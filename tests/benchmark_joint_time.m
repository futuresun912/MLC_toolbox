function benchmark_joint_time(out)
%BENCHMARK_JOINT_TIME Rotate the four presets on trial 1, fold 1.
%   Run in one process with one BLAS thread. Compare per-dataset medians
%   of fit plus prediction. Input loading and metric evaluation are excluded.
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(root,fullfile(root,'function','util'));
names={'BalancedBR','GCVBR','JointBR','JointGCV'};
options=struct('metrics','core','verbose',false,'methods',{names});
mlc_run('flags',options); % Warm up all paths before measuring.
f=fopen(out,'w'); assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,repeat,position,method,train,test,exact,hamming,macroF1,microF1\n');
for name={'flags','emotions','CAL500','scene','yeast','medical','enron','corel5k','tmc2007'}
    [~,~,ids]=read_Data(name{1},5);
    options.foldId=ids(:,1)==1;
    for r=1:numel(names)
        options.methods=circshift(names,[0 r-1]);
        [mu,~,~,info]=mlc_run(name{1},options);
        for j=1:numel(names)
            fprintf(f,'%s,%d,%d,%s',name{1},r,j,info.methods{j});
            fprintf(f,',%.17g',[info.trainSeconds(j),info.testSeconds(j),mu(2:end,j)']);
            fprintf(f,'\n');
        end
    end
end
end
