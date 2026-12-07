function run_classical_model_comparison(mode, nRep)
% Compare fixed-media and feedback conditions under HK and proposed updating rules.
if nargin < 1, mode = "media_scan"; end
if nargin < 2, nRep = 50; end
mode = string(mode);
assert(isscalar(mode) && ismember(mode,["media_scan","attention_scan","proposed_media_s06","hk_fixed"]), ...
    "Unknown comparison mode.");
validateattributes(nRep,{"numeric"},{"scalar","integer","positive"});
[~,here] = opinion_paths();
A = load_opinion_network("facebook") ~= 0;
N = size(A,1);
A(1:N+1:end) = false;
assert(N == 1446 && isequal(A,A'),'Expected undirected Facebook network.');
adj = cell(N,1);
for i = 1:N
    adj{i} = find(A(:,i));
end
neighbors = (N+1)*ones(max(cellfun(@numel,adj)),N);
for i = 1:N
    neighbors(1:numel(adj{i}),i) = adj{i};
end
baseSeed = 20261119;
rounds = 9999;
pool = gcp('nocreate');
if isempty(pool)
    workers = 5;
    if (mode == "attention_scan") || ...
            mode == "media_scan" || mode == "proposed_media_s06"
        cluster = parcluster('Processes');
        workers = min(cluster.NumWorkers,feature('numcores'));
    end
    pool = parpool('Processes',workers);
end
q = parallel.pool.DataQueue;
if mode == "media_scan" || mode == "proposed_media_s06"
    media = (0:10)'/10;
    if mode == "proposed_media_s06"
        [stance,strength,model] = ndgrid(media,0.6,2);
        stem = sprintf('proposed_media_s06_%drep',nRep);
    else
        [stance,strength,model] = ndgrid(media,[0;0.4],1:2);
        stem = sprintf('classical_media_scan_%drep',nRep);
    end
    settings = [stance(:),strength(:),model(:)];
    n = size(settings,1);
    seeds = 20261121+(0:nRep-1)';
    checkpointDir = fullfile(here,[stem '_checkpoints']);
    if ~isfolder(checkpointDir), mkdir(checkpointDir); end
    results = zeros(n,2,nRep);
    afterEach(q,@(rep) fprintf('Media scan repeat %d complete.\n',rep));
    parfor rep = 1:nRep
        file = fullfile(checkpointDir,sprintf('repeat_%02d.mat',rep));
        results(:,:,rep) = media_replicate(file,seeds(rep),settings,N,rounds,neighbors);
        send(q,rep);
    end
    names = ["HK";"Proposed"];
    runs = table(repmat(names(model(:)),nRep,1),repmat(stance(:),nRep,1), ...
        repmat(strength(:),nRep,1),repelem((1:nRep)',n),repelem(seeds,n), ...
        reshape(results(:,1,:),[],1),reshape(results(:,2,:),[],1), ...
        'VariableNames',{'Model','M0','s','Repeat','Seed','GroupPolarization','GroupExtremity'});
    writetable(runs,fullfile(here,[stem '.csv']));
    return
end
if mode == "attention_scan"
    attention = (0:20)'/20;
    n = numel(attention);
    seeds = 20261121+(0:nRep-1)';
    checkpointDir = fullfile(here,sprintf('classical_attention_scan_%drep_checkpoints',nRep));
    if ~isfolder(checkpointDir), mkdir(checkpointDir); end
    results = zeros(2*n,2,nRep);
    afterEach(q,@(rep) fprintf('Attention scan repeat %d complete.\n',rep));
    parfor rep = 1:nRep
        file = fullfile(checkpointDir,sprintf('repeat_%02d.mat',rep));
        results(:,:,rep) = attention_replicate(file,seeds(rep),attention, ...
            N,rounds,neighbors);
        send(q,rep);
    end
    runs = table(repmat([repmat("HK",n,1);repmat("FM-style",n,1)],nRep,1), ...
        repmat(attention,2*nRep,1),repelem((1:nRep)',2*n),repelem(seeds,2*n), ...
        reshape(results(:,1,:),[],1),reshape(results(:,2,:),[],1), ...
        'VariableNames',{'Model','s','Repeat','Seed','GroupPolarization','GroupExtremity'});
    writetable(runs,fullfile(here,sprintf('classical_attention_scan_%drep.csv',nRep)));
    return
end
if mode == "hk_fixed"
    n = nRep;
    metrics = zeros(n,4);
    afterEach(q,@(rep) fprintf('HK pair %d complete.\n',rep));
    parfor rep = 1:n
        rng(baseSeed+rep-1,'twister');
        initial = Init_Opinion(N,1);
        schedule = sample_agents(N,rounds);
        fixed = simulate(initial,1,schedule,neighbors,0);
        feedback = simulate(initial,1,schedule,neighbors,0.4);
        metrics(rep,:) = [fixed,feedback];
        send(q,rep);
    end
    runs = array2table([(1:n)',(baseSeed:baseSeed+n-1)',metrics], ...
        'VariableNames',{'Repeat','Seed','FixedP','FixedD','ExtendedP','ExtendedD'});
    writetable(runs,fullfile(here,sprintf('hk_fixed_media_%drep.csv',nRep)));
    return
end
end

function schedule = sample_agents(N,rounds)
schedule = zeros(72,rounds);
for step = 1:rounds
    schedule(:,step) = randsample(N,72);
end
end

function result = attention_replicate(file,seed,attention,N,rounds,neighbors)
n = numel(attention);
if isfile(file)
    saved = load(file,'result','seed','attention');
    if saved.seed==seed && isequal(saved.attention,attention) && ...
            isequal(size(saved.result),[2*n 2]) && all(isfinite(saved.result),'all')
        result = saved.result;
        return
    end
end
rng(seed,'twister');
initial = Init_Opinion(N,1);
schedule = sample_agents(N,rounds);
result = zeros(2*n,2);
for model = 1:2
    for j = 1:n
        result((model-1)*n+j,:) = simulate(initial,model,schedule, ...
            neighbors,attention(j));
    end
end
save(file,'result','seed','attention');
end

function result = media_replicate(file,seed,settings,N,rounds,neighbors)
if isfile(file)
    saved = load(file,'result','seed','settings');
    if saved.seed==seed && isequal(saved.settings,settings) && ...
            isequal(size(saved.result),[size(settings,1) 2]) && all(isfinite(saved.result),'all')
        result = saved.result;
        return
    end
end
rng(seed,'twister');
initial = Init_Opinion(N,1);
schedule = sample_agents(N,rounds);
result = zeros(size(settings,1),2);
for j = 1:size(settings,1)
    result(j,:) = simulate(initial,settings(j,3),schedule,neighbors, ...
        settings(j,2),settings(j,1));
end
save(file,'result','seed','settings');
end

function metrics = simulate(initial,model,schedule,neighbors,s,M0)
epsilon = 0.4;
tau = 1.6;
if nargin < 6, M0 = 0.8; end
m = M0;
O = initial;
C = nan(size(O));
for step = 1:size(schedule,2)
    ids = schedule(:,step);
    before = O(ids);
    padded = [O;0];
    indices = neighbors(:,ids);
    adjacent = padded(indices);
    present = indices <= numel(O);
    localMean = sum(adjacent,1)'./sum(adjacent~=0,1)';
    speaks = 2-abs(localMean-before)/epsilon-abs(m-before)/tau >= 0;
    C(ids(speaks)) = before(speaks);
    delta = adjacent-before';
    support = present & abs(delta)<=epsilon;
    if model == 1
        delta(~support) = 0;
        change = sum(delta,1)'./(1+sum(support,1)');
    else
        groups = {support,present & delta>=tau,present & delta<=-tau};
        change = zeros(size(before));
        affected = zeros(size(before));
        for group = groups
            mask = group{1};
            count = sum(mask,1)';
            total = sum(delta.*mask,1)';
            change = change+count.*sjbo(total./max(count,1),before,epsilon,tau);
            affected = affected+count;
        end
        change = 0.5*change./max(affected,1);
    end
    change = change+0.5*sjbo(m-before,before,epsilon,tau);
    O(ids) = max(-1,min(1,before+change));
    if any(~isnan(C))
        m = (1-s)*M0+s*mean(C,'omitnan');
    end
end
metrics = [var(O,0),mean(abs(O))];
end

function change = sjbo(delta,self,epsilon,tau)
change = 0.5*delta.*((abs(delta)<epsilon)-(abs(delta)>tau).*(1-abs(self)));
end
