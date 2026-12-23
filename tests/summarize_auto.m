function summary=summarize_auto(file)
%SUMMARIZE_AUTO Check paired GCV results and compute dataset-weighted means.
%   summarize_auto() reads the shipped trials 1, 7 and 8. For a fresh
%   comparison, pass the output of benchmark_adaptive with all four
%   variants. Rare precision and recall pool counts across test rows.
names={'F1GCV','SetGCV','GuardGCV','AutoGCV'};
if nargin==0
    root=fileparts(mfilename('fullpath'));
    files=fullfile(root,{'f1_results.csv','set_results.csv','guard_results.csv','auto_results.csv'});
    trials=[1 7 8];
else
    files={file};
    trials=[];
end
% Numeric fields follow the four identifying columns in benchmark_adaptive.
key={}; dataset={}; method={}; trial=[]; values=[];
for j=1:numel(files)
    f=fopen(files{j},'r'); assert(f>=0,'Cannot open benchmark CSV.');
    closeFile=onCleanup(@()fclose(f));
    fields=strsplit(fgetl(f),',');
    assert(numel(fields)>=34 && strcmp(fields{20},'exact') && strcmp(fields{34},'one'),...
        'Unexpected benchmark CSV format.');
    fmt=['%s%f%s%s' repmat('%f',1,30)];
    if strcmp(fields{end},'strategy'), fmt=[fmt '%s']; end %#ok<AGROW>
    rows=textscan(f,fmt,'Delimiter',',');
    clear closeFile
    dataset=[dataset; rows{1}]; trial=[trial; rows{2}]; %#ok<AGROW>
    method=[method; rows{4}]; values=[values; [rows{5:34}]]; %#ok<AGROW>
    ids=cellfun(@(n,s,k)sprintf('%s/%s/%d',n,s,k),rows{1},rows{3},...
        num2cell(rows{5}),'UniformOutput',false);
    key=[key; ids]; %#ok<AGROW>
end
if isempty(trials), trials=unique(trial(:))'; end
entries=cell(numel(names),numel(trials));
fprintf('Trial  Method     Exact  Hamming   MacroF1   MicroF1   RareP    RareR\n');
for j=1:numel(trials)
    t=trials(j);
    for i=1:numel(names)
        ix=find(trial==t & strcmp(method,names{i}));
        [ids,order]=sort(key(ix)); ix=ix(order);
        assert(~isempty(ix) && numel(unique(ids))==numel(ix),'Missing method or duplicate fold.');
        v=values(ix,:);
        if i==1
            ref=ids; baseline=v;
        else
            assert(isequal(ids,ref),'Different split identifiers.');
            % Test sizes, penalty, eligible labels, positives and 11 ranks.
            cols=[2 3 7 10 20:30];
            assert(isequaln(v(:,cols),baseline(:,cols)),'Inconsistent paired results.');
        end
        [ds,~,group]=unique(dataset(ix));
        scores=zeros(numel(ds),4);
        for k=1:numel(ds)
            scores(k,:)=mean(v(group==k,16:19),1);
        end
        a=mean(scores,1);
        counts=sum(v(:,8:10),1);
        ratios=counts(1)./counts(2:3);
        ratios(counts(2:3)==0)=NaN;
        entries{i,j}=struct('trial',t,'method',names{i},'datasets',numel(ds),'folds',numel(ix),...
            'exact',a(1),'hamming',a(2),'macroF1',a(3),'microF1',a(4),...
            'rareTP',counts(1),'rarePredicted',counts(2),'rarePositives',counts(3),...
            'rarePrecision',ratios(1),'rareRecall',ratios(2));
        fprintf('%5d  %-8s %7.5f  %7.5f   %7.5f   %7.5f %7.5f  %7.5f\n',t,names{i},a,ratios);
    end
end
summary=[entries{:}];
end
