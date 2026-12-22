function k=mlc_cluster_count(value,limit,name)
%MLC_CLUSTER_COUNT Clamp cluster counts and parse simple legacy scales.
if ischar(value) || (isstring(value) && isscalar(value))
    s=regexprep(char(value),'\s+','');
    parts=strsplit(s,'*');
    if strcmp(s,name)
        value=limit;
    elseif numel(parts)==2 && sum(strcmp(parts,name))==1
        value=ceil(limit*str2double(parts{~strcmp(parts,name)}));
    else
        value=str2double(s);
    end
end
validateattributes(value,{'numeric'},{'real','integer','positive','finite','scalar'});
k=min(double(value),limit);
end
