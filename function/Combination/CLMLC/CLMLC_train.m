function [model,time]=CLMLC_train(X,Y,method)
%CLMLC_TRAIN OPLS, local clustering and a meta-label classifier chain.
%   Sun, Kudo and Kimura, A Scalable Clustering-Based Local Multi-Label
%   Classification Method, ECAI 2016, pp. 261-268.
[model,time]=OPLS_train(X,Y,clmlc_pipeline(method));
end
