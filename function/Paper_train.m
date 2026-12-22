function [model,time]=Paper_train(X,Y,method)
%PAPER_TRAIN Optional adapter for the published MLC_Matlab presets.
%   method.param{1}.root points to an existing MLC_Matlab checkout.
%   Pass its root explicitly or place it alongside MLC_toolbox.
timer=tic;
p=method.param{1};
if ~isfield(p,'root') || isempty(p.root)
    p.root=fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'MLC_Matlab');
end
p.root=char(p.root);
if ~isfile(fullfile(p.root,'mlc_paper.m'))
    error('MLCT:Paper','Set opts.paperRoot to the companion MLC_Matlab checkout containing mlc_paper.m.');
end
saved=path;
restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(p.root,'-begin');
root=fileparts(which('mlc_paper'));
[ok,attr]=fileattrib(p.root);
if ~ok || ~strcmp(attr.Name,root)
    error('MLCT:PaperPath','A different mlc_paper.m takes precedence.');
end
% Only training rows reach the companion API. Its empty-query path returns
% the fitted native model without applying the estimator to any rows.
[~,model]=mlc_paper(p.name,X,Y',zeros(0,size(X,2)));
model.paperRoot=root;
time=toc(timer);
end
