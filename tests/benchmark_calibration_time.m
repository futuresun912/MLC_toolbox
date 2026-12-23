function benchmark_calibration_time(out,previous,names,runs)
%BENCHMARK_CALIBRATION_TIME Compare the calibration stage on identical LOO scores.
% Run from the current checkout root with one BLAS thread. Pass a trusted
% 961acd6 checkout as previous. Include only the time inside br_joint_fit.
if nargin<3 || isempty(names)
    names={'flags','emotions','image','CAL500','scene','yeast','medical',...
        'enron','rcv1s1','corel5k','tmc2007','corel16k1','bibtex','delicious','mediamill'};
end
if nargin<4, runs=3; end
validateattributes(runs,{'numeric'},{'scalar','integer','finite','positive'});
if ischar(names) || isstring(names), names=cellstr(names); end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
work=tempname; mkdir(work);
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state,work)); %#ok<NASGU>
ref=fullfile(previous,'function','MLCbase','BR');
cur=fullfile(pwd,'function','MLCbase','BR');
assert(isfile(fullfile(cur,'br_joint_fit.m')) && isfile(fullfile(ref,'br_f1_cuts.m')));
addpath(fullfile(pwd,'function','util'),cur);
% Private folders keep both revisions and their helpers loaded independently.
wrap(work,ref,'previous_fit','br_joint_fit');
wrap(work,ref,'capture_input','BalancedBR_train');
assert(strcmp(which('br_joint_fit'),fullfile(cur,'br_joint_fit.m')));
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,repeat,first,n_labels,n_samples,old_f1,new_f1,new_set,old_cpu,new_cpu,set_cpu\n');
fit={@previous_fit,@br_joint_fit,@br_joint_fit};
for i=1:numel(names)
    name=names{i};
    [X,Y,ids]=read_Data(name,5); train=ids(:,1)~=1;
    p=SetBalancedBRParameter([]); p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
    p.joint=br_joint_options();
    a=capture_input(X(train,:),double(Y(:,train)'>0),struct('param',{{p}}));
    clear X Y
    p.joint=br_joint_options(true); p.joint.adaptive=false; p.joint.f1Blend=.25;
    params={p,p,p};
    params{3}.joint.weights=[2 1 2 4];
    params{3}.joint.balanceSupport=true;
    elapsed=zeros(runs+1,3); cpu=elapsed;
    for r=0:runs
        order=1+mod((0:2)+i+r,3);
        for j=order
            run=fit{j}; p=params{j};
            start=cputime; t=tic;
            result=run(a.model,a.Z,a.Y,p,a.fullSupport);
            elapsed(r+1,j)=toc(t); cpu(r+1,j)=cputime-start;
            if r==0 && j==3
                set_model=result;
            elseif r==0 && ~exist('base','var')
                base=result;
            elseif j==3
                assert(isequaln(set_model,result),'SetGCV changed across runs.');
            else
                assert(isequaln(base,result),'F1GCV changed across runs or revisions.');
            end
        end
        if r==0, continue; end
        fprintf(f,'%s,%d,%d,%d,%d',name,r,order(1),size(a.Y,1),size(a.Y,2));
        fprintf(f,',%.17g',[elapsed(r+1,:) cpu(r+1,:)]); fprintf(f,'\n');
    end
    fprintf('%s %.6f %.6f %.6f\n',name,median(elapsed(2:end,:),1));
    clear a base result set_model
end
end

function wrap(work,source,name,entry)
d=fullfile(work,name); priv=fullfile(d,'private'); mkdir(priv);
copyfile(fullfile(source,'*.m'),priv);
if strcmp(name,'capture_input')
    f=fopen(fullfile(priv,'br_joint_fit.m'),'w'); assert(f>=0);
    fprintf(f,'function a=br_joint_fit(model,Z,Y,p,fullSupport)\n');
    fprintf(f,'a=struct(''model'',model,''Z'',Z,''Y'',Y,''fullSupport'',fullSupport,''threshold'',.5);\nend\n');
    fclose(f);
end
f=fopen(fullfile(d,[name '.m']),'w'); assert(f>=0);
fprintf(f,'function a=%s(varargin)\na=%s(varargin{:});\nend\n',name,entry);
fclose(f); addpath(d);
end

function reset_session(saved,state,work)
path(saved); rng(state); rmdir(work,'s');
end
