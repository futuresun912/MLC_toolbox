% Enable the legacy method folders relative to this script's location.
% The mlc_run entry point manages and restores its own search path.
mlctRoot=fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(mlctRoot,'function')),'-end');
addpath(genpath(fullfile(mlctRoot,'eval')),fullfile(mlctRoot,'plot'),...
    fullfile(mlctRoot,'dataset','preprocessingfunction'),mlctRoot);
clear mlctRoot
