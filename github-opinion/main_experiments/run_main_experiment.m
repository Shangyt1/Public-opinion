function result = run_main_experiment(network, nRep, mediaStances, attention, opts)
% Run the proposed model on Facebook, BA, or fully connected networks.
% Use nRep=1 for a representative run and nRep>1 for repeated simulations.
arguments
    network (1,1) string {mustBeMember(network,["facebook","ba","full"])} = "facebook"
    nRep (1,1) double {mustBeInteger,mustBePositive} = 1
    mediaStances (1,:) double = 0.8
    attention (1,:) double = 0:0.01:1
    opts.NetworkFile (1,1) string = ""
    opts.MaxSteps (1,1) double {mustBeInteger,mustBeGreaterThan(opts.MaxSteps,1)} = 10000
    opts.ActiveCount (1,1) double {mustBeInteger,mustBePositive} = 72
    opts.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20261128
    opts.RecordTimeSeries (1,1) logical = false
    opts.Epsilon (1,1) double {mustBePositive} = 0.4
    opts.Tau (1,1) double {mustBePositive} = 1.6
    opts.Mu (1,1) double = 0.5
    opts.MediaWeight (1,1) double = 0.5
    opts.Tolerance (1,1) double {mustBeNonnegative} = 1e-6
    opts.SaveResults (1,1) logical = true
    opts.UseOneFactorRule (1,1) logical = false
end
assert(~isempty(mediaStances) && all(abs(mediaStances)<=1),'Invalid media stances.');
assert(~isempty(attention) && all(attention>=0 & attention<=1),'Invalid attention grid.');
assert(opts.Epsilon<opts.Tau && opts.Mu>=0 && opts.Mu<=1 ...
    && opts.MediaWeight>=0 && opts.MediaWeight<=1,'Invalid model parameters.');
A=load_opinion_network(network,opts.NetworkFile);
N=size(A,1);
assert(opts.ActiveCount<=N,'Active count exceeds network size.');
rngState=rng;
restore=onCleanup(@() rng(rngState)); %#ok<NASGU>
initialOpinions=nan(N,nRep);
runs=cell(nRep,numel(mediaStances),numel(attention));
p=struct('epsilon',opts.Epsilon,'tau',opts.Tau,'mu',opts.Mu, ...
    'mediaWeight',opts.MediaWeight,'tolerance',opts.Tolerance, ...
    'useOneFactorRule',opts.UseOneFactorRule);
rows=nan(numel(runs),14);
row=0;
for r=1:nRep
    seed=opts.Seed+r-1;
    rng(seed,'twister');
    initialOpinions(:,r)=Init_Opinion(N,1);
    schedule=zeros(opts.MaxSteps-1,opts.ActiveCount,'uint16');
    for t=1:size(schedule,1)
        schedule(t,:)=uint16(randsample(N,opts.ActiveCount));
    end
    for m=1:numel(mediaStances)
        p.mediaStance=mediaStances(m);
        for s=1:numel(attention)
            p.attention=attention(s);
            y=simulate_opinion_condition(A,initialOpinions(:,r),schedule,p,opts.RecordTimeSeries);
            runs{r,m,s}=y;
            row=row+1;
            rows(row,:)=[r,seed,p.mediaStance,p.attention,y.groupP,y.groupD,y.commentP, ...
                y.commentD,y.mediaClimate,y.stopStep,y.meanOpinion,y.commentCount, ...
                y.paperGroupP,y.paperCommentP];
        end
    end
end
metrics=array2table(rows,'VariableNames',{'Repetition','Seed','m0','s', ...
    'GroupP','GroupD','CommentP','CommentD','FinalMediaClimate','StopStep','MeanOpinion', ...
    'CommentCount','RoundedGroupP','RoundedCommentP'});
result=struct('network',network,'mediaStances',mediaStances,'attention',attention, ...
    'settings',opts,'initialOpinions',initialOpinions,'runs',{runs}, ...
    'metrics',metrics,'adjacency',A);
if opts.SaveResults
    [~,outputDir]=opinion_paths();
    stem=fullfile(outputDir,sprintf('main_%s_%drep',network,nRep));
    save([stem,'.mat'],'result','-v7.3');
    writetable(metrics,[stem,'.csv']);
end
end
