function [conf,time]=CLMLC_test(X,Y,Xt,model,method)
%CLMLC_TEST Apply the fitted projection, local assignment and group chain.
[conf,time]=OPLS_test(X,Y,Xt,model,clmlc_pipeline(method));
end
