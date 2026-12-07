function metrics = run_one_factor_sensitivity(parameter, nRep)
% Vary one baseline parameter by -20%, 0%, and +20% on the Facebook network.
arguments
    parameter (1,1) string {mustBeMember(parameter,["Epsilon","Tau","Mu","MediaWeight"])}
    nRep (1,1) double {mustBeInteger,mustBePositive} = 10
end
[~,out]=opinion_paths();
baseline=struct('Epsilon',0.4,'Tau',1.6,'Mu',0.5,'MediaWeight',0.5);
levels=baseline.(char(parameter))*[0.8 1 1.2];
parts=cell(1,numel(levels));
for k=1:numel(levels)
    p=baseline; p.(char(parameter))=levels(k);
    R=run_main_experiment("facebook",nRep,[0 0.4 0.8],0:0.05:1, ...
        Epsilon=p.Epsilon,Tau=p.Tau,Mu=p.Mu,MediaWeight=p.MediaWeight, ...
        MaxSteps=1000,UseOneFactorRule=true,SaveResults=false);
    M=R.metrics;
    M.Parameter=repmat(parameter,height(M),1);
    M.ParameterValue=repmat(levels(k),height(M),1);
    parts{k}=M;
end
metrics=vertcat(parts{:});
writetable(metrics,fullfile(out,sprintf('one_factor_%s_%drep.csv',parameter,nRep)));
end
