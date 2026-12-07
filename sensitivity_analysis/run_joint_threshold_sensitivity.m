function run_joint_threshold_sensitivity(smokeTest, nRep, useArchivedBaseline)
% Run the full trust and rejection threshold grid, optionally using the paper baseline archives.
% Run without arguments for the experiment or with true for an end-to-end check.
if nargin == 0, smokeTest = false; end
if nargin < 2
    nRep = 20;
    if smokeTest, nRep = 3; end
end
assert(ismember(nRep, [3 20]) && (~smokeTest || nRep == 3), ...
    'Use 3 repetitions for the pilot or 20 for the full experiment.');
if nargin < 3, useArchivedBaseline = false; end
[dataDir, resultsRoot] = opinion_paths();
sValues = (0:20)/20;
mediaValues = [0 0.4 0.8];
mediaLabels = {'0','0.4','0.8'};
[tauGrid, epsilonGrid] = ndgrid([1.28 1.60 1.92], [0.32 0.40 0.48]);
thresholds = [epsilonGrid(:), tauGrid(:)];
baseline = [0.40 1.60];
baselineIndex = find(all(thresholds == baseline, 2));
T = 10000;
nActive = 72;
out = fullfile(resultsRoot, sprintf('joint_threshold_sensitivity_%drep', nRep));
if useArchivedBaseline, out = [out,'_archived_baseline']; end
if smokeTest
    sValues = [0 0.05];
    mediaValues = 0.8;
    mediaLabels = {'0.8'};
    out = fullfile(out, 'smoke_test');
end
if ~isfolder(out), mkdir(out); end
A = load_opinion_network('facebook');
N = size(A, 1);
neighborCount = sum(A == 1, 2)';
nMedia = numel(mediaValues);
nS = numel(sValues);
nGroups = size(thresholds, 1);
metricNames = ["PopulationP","PopulationD","CommentP","CommentD","CommentCoverage"];
values = nan(nRep, nS, nGroups, nMedia, numel(metricNames));
if useArchivedBaseline
    for m = 1:nMedia
        file = fullfile(dataDir, ['FA-50-' mediaLabels{m} '.mat']);
        values(:,:,baselineIndex,m,:) = load_baseline(file, A, mediaValues(m), ...
            sValues, nRep, T, nActive, baseline);
    end
end

% Common random inputs for all new conditions within each repetition.
% The archived baseline repetitions have separate, unrecoverable schedules.
oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
initial = zeros(N, nRep);
schedules = zeros(T-1, nActive, nRep, 'uint16');
seeds = 20261125 + (0:nRep-1);
for r = 1:nRep
    rng(seeds(r), 'twister');
    initial(:,r) = Init_Opinion(N, 1);
    for t = 1:T-1
        schedules(t,:,r) = uint16(randperm(N, nActive));
    end
end

groups = 1:nGroups;
if useArchivedBaseline, groups = setdiff(groups, baselineIndex); end
if smokeTest, groups = groups(1); end
[rep, att, group, media] = ndgrid(1:nRep, 1:nS, groups, 1:nMedia);
jobs = [rep(:), att(:), group(:), media(:)];
results = nan(size(jobs,1), numel(metricNames));
checkpointDir = fullfile(out, 'checkpoints');
if ~isfolder(checkpointDir), mkdir(checkpointDir); end
workers = 0;
if ~smokeTest && license('test', 'Distrib_Computing_Toolbox')
    pool = gcp('nocreate');
    if isempty(pool), pool = parpool('local', 4); end
    workers = pool.NumWorkers;
end
fprintf('Running or resuming %d conditions across all repetitions.\n',size(jobs,1));
parfor (j = 1:size(jobs,1), workers)
    r = jobs(j,1); k = jobs(j,2); g = jobs(j,3); m = jobs(j,4);
    settings = [thresholds(g,:), mediaValues(m), sValues(k), seeds(r), T, nActive];
    checkpoint = fullfile(checkpointDir, ...
        sprintf('m%.2f_e%.2f_tau%.2f_s%.2f_rep%02d.mat', ...
        mediaValues(m), thresholds(g,:), sValues(k), r));
    results(j,:) = run_condition(checkpoint, settings, A, neighborCount, ...
        initial(:,r), schedules(:,:,r));
end
for j = 1:size(jobs,1)
    r = jobs(j,1); k = jobs(j,2); g = jobs(j,3); m = jobs(j,4);
    values(r,k,g,m,:) = reshape(results(j,:), 1, 1, 1, 1, []);
end

% Paired comment-minus-population differences within each simulation.
values(:,:,:,:,6) = values(:,:,:,:,3) - values(:,:,:,:,1);
values(:,:,:,:,7) = values(:,:,:,:,4) - values(:,:,:,:,2);
metricNames = [metricNames, "CommentMinusPopulationP", "CommentMinusPopulationD"];
validN = sum(isfinite(values), 1);
means = mean(values, 1, 'omitnan');
halfWidth = nan(size(means));
standardError = std(values, 0, 1, 'omitnan') ./ sqrt(validN);
for n = 2:nRep
    use = validN == n;
    halfWidth(use) = tinv(0.975, n-1) .* standardError(use);
end
lower95 = means - halfWidth;
upper95 = means + halfWidth;
save(fullfile(out, 'joint_threshold_results.mat'), 'values', 'means', 'validN', ...
    'lower95', 'upper95', 'thresholds', 'baselineIndex', 'mediaValues', ...
    'sValues', 'metricNames', 'seeds', 'T', 'nActive');
[~, k, g, m, metric] = ndgrid(1, 1:nS, 1:nGroups, 1:nMedia, 1:numel(metricNames));
writetable(table(reshape(mediaValues(m),[],1), thresholds(g(:),1), ...
    thresholds(g(:),2), reshape(sValues(k),[],1), reshape(metricNames(metric),[],1), ...
    validN(:), means(:), lower95(:), upper95(:), ...
    'VariableNames', {'m0','Epsilon','Tau','s','Metric','N','Mean','Lower95','Upper95'}), ...
    fullfile(out, 'pointwise_ci95.csv'));
[r, k, g, m] = ndgrid(1:nRep, 1:nS, 1:nGroups, 1:nMedia);
source = repmat("New simulation", numel(r), 1);
if useArchivedBaseline, source(g(:) == baselineIndex) = "Archived baseline"; end
conditions = table(reshape(mediaValues(m),[],1), thresholds(g(:),1), ...
    thresholds(g(:),2), reshape(sValues(k),[],1), r(:), source, ...
    'VariableNames', {'m0','Epsilon','Tau','s','Repetition','Source'});
writetable([conditions, array2table(reshape(values,[],numel(metricNames)), ...
    'VariableNames', cellstr(metricNames))], fullfile(out, 'terminal_metrics.csv'));
for m = 1:nMedia
    plot_metric(out, sValues, thresholds, mediaValues(m), m, ...
        means, lower95, upper95, 1, 'Polarization P', 'polarization');
    plot_metric(out, sValues, thresholds, mediaValues(m), m, ...
        means, lower95, upper95, 2, 'Extremity D', 'extremity');
end
fprintf('Results and figures saved to %s\n', out);
end

function metrics = load_baseline(file, A, m0, sValues, nRep, T, nActive, baseline)
archive = load(file, 'A', 'M_init', 'epsilon', 'tau', 'u', 'media_infect', ...
    'T', 'active_each_time', 'Comment_mix_infect', 'Var', 'Menber', ...
    'Var_c', 'Menber_c', 'Num_c');
assert(isequal(archive.A, A) && isequal(archive.M_init, m0) && ...
    isequal([archive.epsilon archive.tau], baseline) && ...
    archive.u == 0.5 && archive.media_infect == 0.5 && ...
    archive.T == T && archive.active_each_time == nActive, ...
    'Baseline settings do not match: %s', file);
indices = zeros(size(sValues));
for k = 1:numel(sValues)
    hit = find(abs(archive.Comment_mix_infect - sValues(k)) < 1e-9);
    assert(isscalar(hit), 'Baseline is missing an s value: %s', file);
    indices(k) = hit;
end
assert(size(archive.Var,1) >= nRep, 'Insufficient baseline repetitions: %s', file);
metrics = cat(5, archive.Var(1:nRep,1,indices), archive.Menber(1:nRep,1,indices), ...
    archive.Var_c(1:nRep,1,indices), archive.Menber_c(1:nRep,1,indices), ...
    archive.Num_c(1:nRep,1,indices)/size(A,1));
metrics = reshape(metrics, nRep, numel(sValues), 1, 1, 5);
for metric = 3:4
    data = metrics(:,:,:,:,metric);
    data(metrics(:,:,:,:,5) == 0) = NaN;
    metrics(:,:,:,:,metric) = data;
end
end

function metrics = run_condition(checkpoint, settings, A, neighborCount, opinions, schedule)
global epsilon tau media_infect u
if isfile(checkpoint)
    try
        saved = load(checkpoint, 'settings', 'metrics');
        if isequal(saved.settings, settings) && isequal(size(saved.metrics), [1 5])
            metrics = saved.metrics;
            return;
        end
    catch
        % An incomplete checkpoint is regenerated.
    end
end
epsilon = settings(1);
tau = settings(2);
media_infect = 0.5;
u = 0.5;
m0 = settings(3);
s = settings(4);
mediaStance = m0;
comments = 2*ones(size(opinions));
for t = 1:size(schedule,1)
    previous = opinions;
    [opinions, ids, posted] = update_single(A, opinions, mediaStance, ...
        double(schedule(t,:)), neighborCount);
    comments(ids) = posted;
    visible = comments ~= 2;
    if any(visible)
        mediaStance = s*mean(comments(visible)) + (1-s)*m0;
    else
        mediaStance = m0;
    end
    if max(abs(opinions - previous)) < 1e-6, break; end
end
% Match the terminal variance and rounding used in main.m and FA-50 files.
visibleComments = comments(comments ~= 2);
metrics = [round(var(round(opinions,4)),4), mean(abs(opinions)), NaN, NaN, ...
    numel(visibleComments)/numel(opinions)];
if ~isempty(visibleComments)
    metrics(3:4) = [round(var(visibleComments),4), mean(abs(visibleComments))];
end
save(checkpoint, 'settings', 'metrics', '-v7');
end

function plot_metric(out, sValues, thresholds, m0, mediaIndex, means, lo, hi, metric, label, fileTag)
fig = figure('Visible','off','Color','w','Position',[100 100 1180 800]);
layout = tiledlayout(fig, 3, 3, 'TileSpacing','compact','Padding','compact');
colors = [0.13 0.35 0.60; 0.78 0.29 0.12];
series = [metric metric+2];
for g = 1:size(thresholds,1)
    ax = nexttile(layout);
    hold(ax, 'on');
    handles = gobjects(1,2);
    for lineIndex = 1:2
        idx = series(lineIndex);
        y = reshape(means(1,:,g,mediaIndex,idx), 1, []);
        lower = reshape(lo(1,:,g,mediaIndex,idx), 1, []);
        upper = reshape(hi(1,:,g,mediaIndex,idx), 1, []);
        edges = diff([false, isfinite(lower) & isfinite(upper), false]);
        starts = find(edges == 1);
        stops = find(edges == -1) - 1;
        color = colors(lineIndex,:);
        for j = 1:numel(starts)
            keep = starts(j):stops(j);
            if numel(keep) == 1
                plot(ax, sValues(keep)*[1 1], [lower(keep), upper(keep)], ...
                    'Color',color,'HandleVisibility','off');
            else
                fill(ax, [sValues(keep), fliplr(sValues(keep))], ...
                    [lower(keep), fliplr(upper(keep))], color, ...
                    'FaceAlpha',0.17,'EdgeColor','none','HandleVisibility','off');
            end
        end
        handles(lineIndex) = plot(ax, sValues, y, 'Color',color,'LineWidth',1.6,'Marker','.');
    end
    title(ax, sprintf('\\epsilon = %.2f, \\tau = %.2f', thresholds(g,:)));
    xlim(ax, [0 1]);
    grid(ax, 'on');
    if g == 1
        key = legend(ax, handles, {'Population','Comment section'}, 'Orientation','horizontal');
        key.Layout.Tile = 'south';
    end
end
title(layout, sprintf('%s at m_0 = %.1f (mean and pointwise 95%% CI)', label, m0));
xlabel(layout, 'Comment attention s');
ylabel(layout, label);
exportgraphics(fig, fullfile(out, sprintf('%s_m%.1f.png', fileTag, m0)), 'Resolution',200);
close(fig);
end
