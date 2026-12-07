% Compare feedback strengths over 50 paired runs and retain full simulation trajectories.
clear; clc;
[dataDir,here]=opinion_paths();
N=1446; T=10000; nRep=50; active_each_time=72;
epsilon_value=0.4; tau_value=1.6; u_value=0.5; media_infect_value=0.5;
M_init=0.8; sValues=[0 0.4 0.6 0.9]; convergence_tol=1e-6; baseSeed=20261121;
networkFile=fullfile(dataDir,'truefacebooknet.mat');
outMat=fullfile(here,'feedback_ablation_50rep_full.mat');
summaryCsv=fullfile(here,'feedback_ablation_50rep_full_summary.csv');
checkpointDir=fullfile(here,'feedback_ablation_50rep_checkpoints');
if ~isfolder(checkpointDir), mkdir(checkpointDir); end
net=load(networkFile,'A'); A=net.A;
assert(isequal(size(A),[N N]),'Unexpected Facebook network size.');
Neibor_Num=sum(A==1,2)'; nS=numel(sValues); time=0:(T-1);

checkpointFiles=dir(fullfile(checkpointDir,'rep*_s_*.mat'));
global progressCount;
progressCount=numel(checkpointFiles);
if progressCount>nRep*nS, progressCount=0; end
q=parallel.pool.DataQueue;
afterEach(q,@progress_callback);
pool=gcp('nocreate');
if isempty(pool), pool=parpool('local',8); end
sharedDir=fileparts(which('update_single'));
pctRunOnAll(sprintf('addpath(''%s'')',strrep(sharedDir,'''','''''')));
addAttachedFiles(pool,{fullfile(here,'update_single.m'),fullfile(here,'Init_Opinion.m')});
fprintf('Resuming: %d/200 conditions checkpointed; %d workers.\n',progressCount,pool.NumWorkers);

repResults=cell(nRep,1); runTimer=tic;
parfor r=1:nRep
    repResults{r}=simulate_repetition(r,A,Neibor_Num,N,T,nS,nRep,active_each_time, ...
        epsilon_value,tau_value,u_value,media_infect_value,M_init,sValues, ...
        convergence_tol,baseSeed,checkpointDir,q);
end

shape=[nRep nS T];
mTrajectory=nan(shape); perceivedMediaClimate=nan(shape);
groupPolarization=nan(shape); groupExtremity=nan(shape); groupMeanOpinion=nan(shape);
commenterCount=nan(shape); newExpressions=nan(shape);
commentPolarization=nan(shape); commentExtremity=nan(shape); commentMean=nan(shape);
convergenceStep=nan(nRep,nS); lastRecordedStep=T*ones(nRep,nS);
initialOpinions=nan(N,nRep); finalGroupOpinions=nan(N,nRep,nS);
finalCommentOpinions=2*ones(N,nRep,nS); conditionComplete=false(nRep,nS);
for r=1:nRep
    R=repResults{r}; initialOpinions(:,r)=R.initialOpinions;
    mTrajectory(r,:,:)=R.mTrajectory; perceivedMediaClimate(r,:,:)=R.perceivedMediaClimate;
    groupPolarization(r,:,:)=R.groupPolarization; groupExtremity(r,:,:)=R.groupExtremity;
    groupMeanOpinion(r,:,:)=R.groupMeanOpinion; commenterCount(r,:,:)=R.commenterCount;
    newExpressions(r,:,:)=R.newExpressions; commentPolarization(r,:,:)=R.commentPolarization;
    commentExtremity(r,:,:)=R.commentExtremity; commentMean(r,:,:)=R.commentMean;
    convergenceStep(r,:)=R.convergenceStep; finalGroupOpinions(:,r,:)=R.finalGroupOpinions;
    finalCommentOpinions(:,r,:)=R.finalCommentOpinions; conditionComplete(r,:)=true;
end
parameters=struct('N',N,'T',T,'nRep',nRep,'active_each_time',active_each_time, ...
    'epsilon',epsilon_value,'tau',tau_value,'u',u_value,'media_infect',media_infect_value, ...
    'M_init',M_init,'sValues',sValues,'baseSeed',baseSeed,'convergence_tol',convergence_tol, ...
    'workers',pool.NumWorkers,'fullHorizon',true);
elapsedSeconds=toc(runTimer);
save(outMat,'time','sValues','mTrajectory','perceivedMediaClimate','groupPolarization', ...
    'groupExtremity','groupMeanOpinion','commenterCount','newExpressions','commentPolarization', ...
    'commentExtremity','commentMean','convergenceStep','lastRecordedStep','initialOpinions', ...
    'finalGroupOpinions','finalCommentOpinions','conditionComplete','parameters','elapsedSeconds','-v7.3');

finalGroupP=reshape(groupPolarization(:,:,end),nRep,nS);
finalGroupE=reshape(groupExtremity(:,:,end),nRep,nS);
finalGroupMean=reshape(groupMeanOpinion(:,:,end),nRep,nS);
finalCommentP=reshape(commentPolarization(:,:,end),nRep,nS);
finalCommentE=reshape(commentExtremity(:,:,end),nRep,nS);
finalCommenters=reshape(commenterCount(:,:,end),nRep,nS);
finalMedia=reshape(mTrajectory(:,:,end),nRep,nS);
finalPerception=reshape(perceivedMediaClimate(:,:,end),nRep,nS);
repColumn=repelem((1:nRep)',nS); sColumn=repmat(sValues(:),nRep,1);
finalSummary=table(repColumn,sColumn,reshape(finalMedia',[],1),reshape(finalPerception',[],1), ...
    reshape(finalCommenters',[],1),reshape(finalGroupMean',[],1),reshape(finalGroupP',[],1), ...
    reshape(finalGroupE',[],1),reshape(finalCommentP',[],1),reshape(finalCommentE',[],1), ...
    'VariableNames',{'Repetition','s','FinalMediaClimate','FinalMeanPerceivedMediaClimate', ...
    'FinalCommenterCount','FinalGroupMeanOpinion','FinalGroupPolarization','FinalGroupExtremity', ...
    'FinalCommentPolarization','FinalCommentExtremity'});
writetable(finalSummary,summaryCsv);
fprintf('Experiment complete in %.1f min. Data: %s\nSummary: %s\n',elapsedSeconds/60,outMat,summaryCsv);

function R=simulate_repetition(r,A,Neibor_Num,N,T,nS,nRep,active_each_time, ...
    epsilon_value,tau_value,u_value,media_infect_value,M_init,sValues, ...
    convergence_tol,baseSeed,checkpointDir,q)
global epsilon tau u media_infect;
epsilon=epsilon_value; tau=tau_value; u=u_value; media_infect=media_infect_value;
rng(baseSeed+r-1,'twister'); O0=Init_Opinion(N,1);
updateMap=zeros(T-1,active_each_time,'uint16');
for step=1:(T-1), updateMap(step,:)=uint16(randsample(1:N,active_each_time)); end
R=struct(); shape=[nS T];
fields={'mTrajectory','perceivedMediaClimate','groupPolarization','groupExtremity', ...
    'groupMeanOpinion','commenterCount','newExpressions','commentPolarization','commentExtremity','commentMean'};
for f=1:numel(fields), R.(fields{f})=nan(shape); end
R.convergenceStep=T*ones(1,nS); R.lastRecordedStep=T*ones(1,nS);
R.finalGroupOpinions=nan(N,nS); R.finalCommentOpinions=2*ones(N,nS); R.initialOpinions=O0;
for k=1:nS
    s=sValues(k); checkpointFile=fullfile(checkpointDir,sprintf('rep%02d_s_%0.2f.mat',r,s));
    if isfile(checkpointFile)
        try
            saved=load(checkpointFile,'trace'); tr=saved.trace;
            for f=1:numel(fields)
                tmp=R.(fields{f}); tmp(k,:)=tr.(fields{f})(:).'; R.(fields{f})=tmp;
            end
            R.convergenceStep(k)=tr.convergenceStep; R.lastRecordedStep(k)=tr.lastRecordedStep;
            R.finalGroupOpinions(:,k)=tr.finalGroupOpinions; R.finalCommentOpinions(:,k)=tr.finalCommentOpinions;
            send(q,sprintf('rep %d/%d | s=%.2f | resumed checkpoint',r,nRep,s));
            continue;
        catch
            warning('Unreadable checkpoint; recomputing repetition %d, s=%.2f.',r,s);
        end
    end
    O=O0; C=2*ones(N,1); m=M_init; q0=state_metrics(O,C,m,0,tau);
    R.mTrajectory(k,1)=q0.m; R.perceivedMediaClimate(k,1)=q0.perception;
    R.groupPolarization(k,1)=q0.groupPolarization; R.groupExtremity(k,1)=q0.groupExtremity;
    R.groupMeanOpinion(k,1)=q0.groupMeanOpinion; R.commenterCount(k,1)=q0.commenterCount;
    R.newExpressions(k,1)=q0.newExpressions; R.commentPolarization(k,1)=q0.commentPolarization;
    R.commentExtremity(k,1)=q0.commentExtremity; R.commentMean(k,1)=q0.commentMean;
    didConverge=false;
    for step=1:(T-1)
        ids=double(updateMap(step,:)); Oprev=O;
        [O,commentAgent,OToComment]=update_single(A,O,m,ids,Neibor_Num);
        C(commentAgent)=OToComment; active=C~=2; nSpeaking=sum(active);
        if nSpeaking>0
            c=C(active); m=s*mean(c)+(1-s)*M_init; newCount=numel(commentAgent);
        else
            c=[]; m=M_init; newCount=0;
        end
        ti=step+1; z=state_metrics(O,C,m,newCount,tau);
        R.mTrajectory(k,ti)=z.m; R.perceivedMediaClimate(k,ti)=z.perception;
        R.groupPolarization(k,ti)=z.groupPolarization; R.groupExtremity(k,ti)=z.groupExtremity;
        R.groupMeanOpinion(k,ti)=z.groupMeanOpinion; R.commenterCount(k,ti)=z.commenterCount;
        R.newExpressions(k,ti)=z.newExpressions; R.commentPolarization(k,ti)=z.commentPolarization;
        R.commentExtremity(k,ti)=z.commentExtremity; R.commentMean(k,ti)=z.commentMean;
        if ~didConverge && max(abs(O-Oprev))<convergence_tol
            R.convergenceStep(k)=ti; didConverge=true;
        end
    end
    R.lastRecordedStep(k)=T; R.finalGroupOpinions(:,k)=O; R.finalCommentOpinions(:,k)=C;
    trace=struct();
    for f=1:numel(fields)
        tmp=R.(fields{f}); trace.(fields{f})=tmp(k,:).';
    end
    trace.convergenceStep=R.convergenceStep(k); trace.lastRecordedStep=T;
    trace.finalGroupOpinions=O; trace.finalCommentOpinions=C;
    save(checkpointFile,'trace','-v7.3');
    send(q,sprintf('rep %d/%d | s=%.2f | first threshold=%d | full horizon=%d', ...
        r,nRep,s,R.convergenceStep(k),T));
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

function progress_callback(msg)
global progressCount; progressCount=progressCount+1;
fprintf('Progress %d/200 (%.1f%%) | %s\n',progressCount,100*progressCount/200,msg);
end
