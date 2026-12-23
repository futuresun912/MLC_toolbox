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
    [a,info,R,W,U]=br_gcv(G,B,901,nnz(Y{1}),.3,[1 8 .5 .25]);
    assert(norm(R'*R-G-a*eye(size(G)),'fro')<1e-8);
    assert(norm(W-(R\(R'\B)),'fro')<1e-8);
    assert(norm(U*R-eye(size(G)),'fro')<1e-8);
    % The kernel path requests a lower factor in the same coordinates as
    % its fixed-penalty fit, including the zero-response tie case.
    [b,g,C,V]=br_gcv(G,B,901,nnz(Y{1}),.3,[1 8 .5 .25],true);
    assert(a==b && norm(C*C'-G-b*eye(size(G)),'fro')<1e-8);
    assert(norm(V-W,'fro')<1e-8 && norm(info.loss-g.loss,inf)<1e-9);
    if ~nnz(Y{1}), assert(info.index==1 && g.index==1); end
end
% Direct and reused inverse factors must give the same leverage on tall
% sparse designs. The selected factor can precede the last grid point.
P=sparse(A(:,1:64));
P(:,8:end)=0;
D=full(P'*P);
[~,~,R,~,U]=br_gcv(D,zeros(64,1),901,0,.3,[1 8 .5 .25]);
assert(isequal(br_leverage(P,R,93,U),br_leverage(P,R,93)));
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
% Compare landmark-column reuse with one unsliced kernel block. BLAS
% may round the last few columns differently on nonaligned widths.
X=randn(420,53); Y=double(rand(7,420)>.6);
p=SetBalancedBRParameter([]); p.penaltyScales=[1 .25 .5 2 4 8];
[k,d]=KernelBR_fit(X,Y,220,.18,p);
K=kernelbr_block(k,X); G=kernelbr_block(k,X(d.centers,:));
R=chol((G+G')/2+1e-8*eye(220),'lower');
F=R\K;
[a,g]=br_gcv(F*F',F*Y',420,nnz(Y),.18,p.penaltyScales);
assert(a==k.lambda && norm(k.gcv.loss-g.loss,inf)<1e-10);
assert(norm(k.gcv.df-g.df,inf)<1e-9);
U=chol(F*F'+a*eye(220),'lower');
W=R'\(U'\(U\(F*Y')));
[~,scores]=KernelBR_predict(k,X);
assert(max(abs(scores(:)-reshape(W'*K,[],1)))<1e-10);
% A capped linear calibration sample still uses the full ridge fit. Verify
% row order, responses and the rare-label population against a full solve.
X=sparse(double(rand(16511,14)<.05));
Y=double(rand(16511,5)<.28); Y(:,5)=0; Y(1:20,5)=1;
p.joint=br_joint_options(true);
m=struct('param',{{p}});
k=BalancedBR_train(X,Y,m);
A=br_unit_design(X);
G=full(A'*A)+k.lambda*eye(size(A,2));
W=G\full(A'*Y);
h=sum((full(A)/chol(G)).^2,2);
Z=bsxfun(@rdivide,A*W-bsxfun(@times,h,Y),1-h);
rows=br_joint_sample(p,size(X,1),size(Y,2));
base=struct('active',any(Y,1)','constantOne',all(Y,1)','nonempty',all(any(Y,2)));
ref=br_joint_fit(base,Z(rows,:)',Y(rows,:)',p,sum(Y,1)');
assert(k.linear && numel(rows)==16384 && norm(W-k.weights,'fro')<1e-10);
assert(isequal(k.threshold,ref.threshold) && isequal(k.decision.utility,ref.decision.utility));
[scores,~,H]=BalancedBR_test([],[],X(1:113,:),k,m);
[hh,ss]=br_decisions(ref,(A(1:113,:)*W)');
assert(norm(ss'-scores,'fro')<1e-9 && isequal(H,hh'));
fprintf('PASS blocked binary Gram, selected solve and sampled calibration.\n');
end

function reset_session(saved,state)
path(saved); rng(state);
end
