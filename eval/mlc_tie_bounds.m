function [last,first]=mlc_tie_bounds(tied,hit)
%MLC_TIE_BOUNDS Linear limits of each positive's group in sorted columns.
%   tied(i,j) compares positions i and i+1. Each column starts a new
%   group, even when its first score equals the previous column's last.
starts=[true(1,size(hit,2));~tied];
group=cumsum(starts(:));
g=group(hit(:));
limits=[find(starts(:))-1;numel(hit)];
last=limits(g+1);
if nargout>1, first=limits(g)+1; end
end
