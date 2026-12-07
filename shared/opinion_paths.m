function [dataDir, outputDir] = opinion_paths()
% Locate external input data and create the experiment output directory.
repo = fileparts(fileparts(mfilename('fullpath')));
dataDir = getenv('OPINION_DATA_DIR');
if isempty(dataDir), dataDir = fullfile(fileparts(repo),'opinion-data'); end
outputDir = getenv('OPINION_RESULTS_DIR');
if isempty(outputDir), outputDir = fullfile(fileparts(repo),'opinion-results'); end
if ~isfolder(outputDir), mkdir(outputDir); end
end
