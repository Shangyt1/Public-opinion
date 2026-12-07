function fig = plot_polarization_extremity(metricsFile, mediaStance, useRoundedPolarization)
% Plot final polarization and extremity versus comment section attention.
if nargin<3, useRoundedPolarization=false; end
data=readtable(metricsFile);
data=data(abs(data.m0-mediaStance)<1e-9,:);
assert(~isempty(data),'No results match the specified initial media stance.');
s=unique(data.s);
names={'GroupP','CommentP';'GroupD','CommentD'};
if useRoundedPolarization, names(1,:)={'RoundedGroupP','RoundedCommentP'}; end
fig=figure('Color','w');
tiledlayout(fig,1,2);
for panel=1:2
    ax=nexttile; hold(ax,'on');
    for j=1:2
        y=arrayfun(@(a) mean(data.(names{panel,j})(data.s==a),'omitnan'),s);
        plot(ax,s,y,'LineWidth',1.5);
    end
    xlabel(ax,'Comment section attention');
    labels={'Polarization','Extremity'};
    ylabel(ax,labels{panel});
    legend(ax,{'Group','Visible comments'},'Location','best');
end
end
