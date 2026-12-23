function test_evaluation_parity()
%TEST_EVALUATION_PARITY Check both ranking directions across block boundaries.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path;
restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(fullfile(root,'eval'));
% With 2^18 entries per block, the last example and the last label each
% form a singleton block. Include mixed ties at both ends and implicit zero.
n=513; L=512;
S=zeros(n,L); Y=false(n,L);
i=(1:n)';
ix=sub2ind([n L],i,mod(7*i,L)+1);
S(ix)=2; Y(ix)=true;
S(:,1:2)=-2; S(:,L-1:L)=2;
Y(:,1)=mod(i,3)==1; Y(:,L)=mod(i,4)==1;
Y(1,:)=false; Y(2,:)=true;
Y(end,[2 10 L-1])=true;
H=S>0;
% The compact algorithm accounts for unmaterialized zeros independently.
ref=Evaluation(sparse(Y),sparse(S),sparse(H));
compare(Evaluation(Y,S,H),ref);
compare(Evaluation(sparse(Y),single(S),H),ref);
compare(Evaluation(2*Y-1,int16(S),2*H-1),ref);
% Swapping the axes interchanges row and column tie patterns.
compare(Evaluation(Y',S',H'),Evaluation(sparse(Y'),sparse(S'),sparse(H')));
fprintf('PASS dense and compact ranking with mixed ties and singleton blocks.\n');
end

function compare(a,b)
for key=fieldnames(a)'
    x=a.(key{1}); y=b.(key{1});
    assert(isequaln(x,y) || abs(x-y)<1e-12);
end
end
