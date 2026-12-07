function A = load_opinion_network(network, networkFile)
% Load a fixed paper topology, or construct the fully connected topology.
if nargin < 2, networkFile = ''; end
networkFile=char(networkFile);
[dataDir,~] = opinion_paths();
if isempty(networkFile)
    switch lower(char(network))
        case 'facebook'
            networkFile = fullfile(dataDir,'truefacebooknet.mat');
        case 'ba'
            networkFile = fullfile(dataDir,'BA-11-101.mat');
        case 'full'
            A = ones(1446)-eye(1446);
            return;
        otherwise
            error('Network must be facebook, ba, or full.');
    end
end
assert(isfile(networkFile),'Network input file not found: %s',networkFile);
data = load(networkFile,'A');
assert(isfield(data,'A'),'Network file must contain adjacency matrix A.');
A = data.A;
assert(ismatrix(A) && size(A,1)==size(A,2) && isequal(A,A.') ...
    && all(diag(A)==0) && all(A(:)==0 | A(:)==1) && all(sum(A,1)>0), ...
    'Expected a binary, symmetric adjacency matrix without loops or isolated nodes.');
end
