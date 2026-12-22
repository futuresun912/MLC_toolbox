function [conf,time,pred]=Paper_test(~,~,T,model,~)
%PAPER_TEST Preserve the native decisions separately from ranking scores.
timer=tic;
if size(T,2)~=model.width, error('MLCT:Width','Unexpected feature count.'); end
if size(T,1)==0
    pred=zeros(0,model.labels); conf=pred; time=toc(timer); return
end
folder=model.method;
if strcmp(folder,'CLMLC_V13'), folder='CLMLC'; end
if strcmp(folder,'EoCC'), folder='oCC'; end
source=fullfile(model.paperRoot,'papers',folder);
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(source,'-begin');
if ~strcmp(which([folder '_predict']),fullfile(source,[folder '_predict.m']))
    error('MLCT:PaperPath','Cannot resolve the companion predictor.');
end
switch folder
    case 'PACC'
        [pred,~,conf]=PACC_predict(model.native,T);
    case 'PACCLDF'
        [pred,conf]=PACCLDF_predict(model.native,T);
    case 'CLMLC'
        [h,s]=CLMLC_predict(model.native,T); pred=h'; conf=s';
    case 'MLSF'
        [h,~,s]=MLSF_predict(model.native,T); pred=h'; conf=s';
    case 'oCC'
        [h,~,s]=oCC_predict(model.native,T); pred=h'; conf=s';
    otherwise
        error('MLCT:Paper','Unknown companion model.');
end
pred=double(pred); time=toc(timer);
end

function reset_session(saved,state)
path(saved); rng(state);
end
