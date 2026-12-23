function test_br_reuse()
%TEST_BR_REUSE Check the chosen Cholesky solve and sampled calibration.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(fullfile(root,'function','MLCbase','BR'));
rng(15,'twister');
% Non-square feature panels, zero and duplicate columns and an empty row.
X=sparse(double(rand(901,259)<.09));
X(:,259)=0; X(:,4)=X(:,3); X(3,:)=0;
A=br_unit_design(X);
G=br_unit_gram(A);
assert(norm(G-full(A'*A),'fro')<1e-8);
for Y={zeros(901,4),double(rand(901,6)>.8)}
    B=full(A'*Y{1});
    [a,info,R,W]=br_gcv(G,B,901,nnz(Y{1}),.3,[1 8 .5 .25]);
    assert(norm(R'*R-G-a*eye(size(G)),'fro')<1e-8);
    assert(norm(W-(R\(R'\B)),'fro')<1e-8);
    if ~nnz(Y{1}), assert(info.index==1); end
end
% Without diagnostics, only the selected rows need leverage values.
% Requesting the full diagonal must produce the same calibrated model.
X=randn(16900,4); Y=double(rand(4,16900)>.62);
p=SetBalancedBRParameter([]); p.joint=br_joint_options();
for s={[],[1 .25 .5 2 4 8]}
    p.penaltyScales=s{1};
    k=KernelBR_fit(X,Y,16,.18,p);
    [ref,d]=KernelBR_fit(X,Y,16,.18,p);
    [h,z]=KernelBR_predict(k,X(1:100,:));
    [hh,zz]=KernelBR_predict(ref,X(1:100,:));
    assert(isequal(h,hh) && norm(z-zz,'fro')<1e-8 && numel(d.leverage)==16900);
    assert(k.decision.rows==16384 && isequal(k.decision,ref.decision));
end
fprintf('PASS blocked binary Gram, selected solve and sampled calibration.\n');
end

function reset_session(saved,state)
path(saved); rng(state);
end
