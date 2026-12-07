% Compare selective expression with full expression using matched initial states and update schedules.
clear; clc;
[dataDir,here]=opinion_paths();
baselineFile=fullfile(here,'feedback_ablation_50rep_full.mat');
networkFile=fullfile(dataDir,'truefacebooknet.mat');
outMat=fullfile(here,'selectivity_ablation_50rep.mat');
outCsv=fullfile(here,'selectivity_ablation_50rep_summary.csv');
assert(isfile(baselineFile),'The completed 50-repetition baseline MAT file is required.');
B=load(baselineFile); net=load(networkFile,'A'); A=net.A;
N=1446; T=10000; nRep=50; active_each_time=72; sValues=[0 0.4 0.6 0.9];
epsilon_value=0.4; tau_value=1.6; u_value=0.5; media_infect_value=0.5;
M_init=0.8; convergence_tol=1e-6; baseSeed=B.parameters.baseSeed;
assert(isequal(size(A),[N N]));
assert(isequal(B.parameters.sValues,sValues) && B.parameters.T==T && B.parameters.nRep==50);
Neibor_Num=sum(A==1,2)';

% Recreate the original deterministic initial states and update schedules.
scheduleCell=cell(nRep,1); initialCheck=nan(N,nRep);
for r=1:nRep
    rng(baseSeed+r-1,'twister');
    initialCheck(:,r)=Init_Opinion(N,1);
    map=zeros(T-1,active_each_time,'uint16');
    for step=1:T-1, map(step,:)=uint16(randsample(1:N,active_each_time)); end
    scheduleCell{r}=map;
end
assert(max(abs(initialCheck-B.initialOpinions(:,1:nRep)),[],'all')<1e-12, ...
    'Recreated initial opinions do not match the full-model baseline.');
fprintf('Paired check passed: initial opinions match baseline reps 1-%d.\n',nRep);

pool=gcp('nocreate'); if isempty(pool), pool=parpool('local',8); end
addAttachedFiles(pool,{fullfile(here,'update_single.m'),fullfile(here,'Init_Opinion.m')});
noSelection=cell(nRep,1); timer=tic;
parfor r=1:nRep
    noSelection{r}=simulate_all_selected(r,A,Neibor_Num,N,T,active_each_time, ...
        epsilon_value,tau_value,u_value,media_infect_value,M_init,sValues, ...
        convergence_tol,initialCheck(:,r),scheduleCell{r});
    fprintf('Completed no-selection repetition %d/%d.\n',r,nRep);
end

fields={'mTrajectory','perceivedMediaClimate','groupPolarization','groupExtremity', ...
    'groupMeanOpinion','commenterCount','newExpressions','commentPolarization', ...
    'commentExtremity','commentMean'};
shape=[nRep numel(sValues) T];
for f=1:numel(fields), noSel.(fields{f})=nan(shape); end
noSel.convergenceStep=T*ones(nRep,numel(sValues));
noSel.finalGroupOpinions=nan(N,nRep,numel(sValues));
noSel.finalCommentOpinions=2*ones(N,nRep,numel(sValues));
noSel.initialOpinions=initialCheck; updateSchedules=zeros(nRep,T-1,active_each_time,'uint16');
for r=1:nRep
    R=noSelection{r}; updateSchedules(r,:,:)=scheduleCell{r};
    for f=1:numel(fields), noSel.(fields{f})(r,:,:)=R.(fields{f}); end
    noSel.convergenceStep(r,:)=R.convergenceStep;
    noSel.finalGroupOpinions(:,r,:)=R.finalGroupOpinions;
    noSel.finalCommentOpinions(:,r,:)=R.finalCommentOpinions;
end

% Copy the matching selective-expression baseline from the completed 50-run MAT.
baseline=struct();
for f=1:numel(fields), baseline.(fields{f})=B.(fields{f})(1:nRep,:,:); end
baseline.convergenceStep=B.convergenceStep(1:nRep,:);
baseline.finalGroupOpinions=B.finalGroupOpinions(:,1:nRep,:);
baseline.finalCommentOpinions=B.finalCommentOpinions(:,1:nRep,:);
baseline.initialOpinions=B.initialOpinions(:,1:nRep);
assert(max(abs(squeeze(baseline.groupMeanOpinion(:,1,:))- ...
    squeeze(noSel.groupMeanOpinion(:,1,:))),[],'all')<1e-10, ...
    'Negative-control check failed: group trajectory differs at s=0.');

parameters=struct('N',N,'T',T,'nRep',nRep,'active_each_time',active_each_time, ...
    'epsilon',epsilon_value,'tau',tau_value,'u',u_value,'media_infect',media_infect_value, ...
    'M_init',M_init,'sValues',sValues,'baseSeed',baseSeed, ...
    'convergence_tol',convergence_tol,'workers',pool.NumWorkers, ...
    'selectiveDefinition','update_single accepts comment only when climate>=0', ...
    'noSelectionDefinition','all 72 selected agents express their pre-update opinion');
elapsedSeconds=toc(timer); time=0:T-1;
save(outMat,'time','sValues','parameters','baseline','noSel','updateSchedules', ...
    'elapsedSeconds','-v7.3');

% Summarize paired terminal results and differences (no-selection minus baseline).
summaryCells=cell(nRep*numel(sValues),18); idx=0;
for k=1:numel(sValues)
    for r=1:nRep
        idx=idx+1; s=sValues(k);
        bg=baseline.finalGroupOpinions(:,r,k); ng=noSel.finalGroupOpinions(:,r,k);
        bc=baseline.finalCommentOpinions(:,r,k); bc=bc(bc~=2);
        nc=noSel.finalCommentOpinions(:,r,k); nc=nc(nc~=2);
        vals={r,s,mean(baseline.mTrajectory(r,k,end)),mean(noSel.mTrajectory(r,k,end)), ...
            baseline.commenterCount(r,k,end),noSel.commenterCount(r,k,end), ...
            mean(bc),mean(nc),var(bg,0),var(ng,0),mean(abs(bg)),mean(abs(ng)), ...
            var(bc,0),var(nc,0),mean(abs(bc)),mean(abs(nc)), ...
            baseline.convergenceStep(r,k),noSel.convergenceStep(r,k)};
        summaryCells(idx,:)=vals;
    end
end
rows=cell2table(summaryCells,'VariableNames',{'Repetition','s', ...
    'SelectiveFinalMediaClimate','AllExpressFinalMediaClimate', ...
    'SelectiveUniqueCommenters','AllExpressUniqueCommenters', ...
    'SelectiveCommentMean','AllExpressCommentMean', ...
    'SelectiveGroupPolarization','AllExpressGroupPolarization', ...
    'SelectiveGroupExtremity','AllExpressGroupExtremity', ...
    'SelectiveCommentPolarization','AllExpressCommentPolarization', ...
    'SelectiveCommentExtremity','AllExpressCommentExtremity', ...
    'SelectiveThresholdStep','AllExpressThresholdStep'});
writetable(rows,outCsv);
fprintf('Completed %d paired all-express runs in %.1f min.\nData: %s\nSummary: %s\n', ...
    nRep*numel(sValues),elapsedSeconds/60,outMat,outCsv);

function R=simulate_all_selected(r,A,Neibor_Num,N,T,active_each_time, ...
    epsilon_value,tau_value,u_value,media_infect_value,M_init,sValues, ...
    convergence_tol,O0,updateMap)
global epsilon tau u media_infect;
epsilon=epsilon_value; tau=tau_value; u=u_value; media_infect=media_infect_value;
nS=numel(sValues); fields={'mTrajectory','perceivedMediaClimate','groupPolarization', ...
    'groupExtremity','groupMeanOpinion','commenterCount','newExpressions', ...
    'commentPolarization','commentExtremity','commentMean'};
metricNames={'m','perception','groupPolarization','groupExtremity','groupMeanOpinion', ...
    'commenterCount','newExpressions','commentPolarization','commentExtremity','commentMean'};
for f=1:numel(fields), R.(fields{f})=nan(nS,T); end
R.convergenceStep=T*ones(1,nS); R.finalGroupOpinions=nan(N,nS);
R.finalCommentOpinions=2*ones(N,nS);
for k=1:nS
    s=sValues(k); O=O0; C=2*ones(N,1); m=M_init; didConverge=false;
    q=state_metrics(O,C,m,0,tau);
    for f=1:numel(fields), R.(fields{f})(k,1)=q.(metricNames{f}); end
    for step=1:T-1
        ids=double(updateMap(step,:)); Oprev=O;
        [O,~,~]=update_single(A,O,m,ids,Neibor_Num);
        % Ablation: every selected agent expresses the opinion held before updating.
        C(ids)=Oprev(ids); active=C~=2; m=s*mean(C(active))+(1-s)*M_init;
        q=state_metrics(O,C,m,numel(ids),tau); ti=step+1;
        for f=1:numel(fields), R.(fields{f})(k,ti)=q.(metricNames{f}); end
        if ~didConverge && max(abs(O-Oprev))<convergence_tol
            R.convergenceStep(k)=ti; didConverge=true;
        end
    end
    R.finalGroupOpinions(:,k)=O; R.finalCommentOpinions(:,k)=C;
    fprintf('rep %d: s=%.2f done; threshold step=%d\n',r,s,R.convergenceStep(k));
end
end

function q=state_metrics(O,C,m,newCount,tau)
speaking=C~=2; n=sum(speaking); q.m=m;
q.perception=mean(1-abs(m-O)/tau); q.groupPolarization=var(O,0);
q.groupExtremity=mean(abs(O)); q.groupMeanOpinion=mean(O);
q.commenterCount=n; q.newExpressions=newCount;
if n>0
    c=C(speaking); q.commentPolarization=var(c,0);
    q.commentExtremity=mean(abs(c)); q.commentMean=mean(c);
else
    q.commentPolarization=NaN; q.commentExtremity=NaN; q.commentMean=NaN;
end
end
