function fig = plot_media_opinion_climate(resultFile, mediaStance, attentionLevels, quantity)
% Plot the media opinion climate or the selected individuals' mean perceived media score.
if nargin<4, quantity='climate'; end
switch lower(char(quantity))
    case 'climate', column=5; label='Media opinion climate';
    case 'perceived', column=6; label='Mean perceived media score';
    otherwise, error('Quantity must be climate or perceived.');
end
S=load(resultFile,'result'); R=S.result;
m=find(abs(R.mediaStances-mediaStance)<1e-9,1);
assert(~isempty(m),'Initial media stance not found.');
if nargin<3, attentionLevels=R.attention; end
fig=figure('Color','w'); ax=axes(fig); hold(ax,'on');
for s=attentionLevels(:).'
    k=find(abs(R.attention-s)<1e-9,1);
    assert(~isempty(k),'Attention level not found: %g',s);
    runs=R.runs(:,m,k);
    assert(all(cellfun(@(r) ~isempty(r.trace),runs)), ...
        'Run the main experiment with RecordTimeSeries=true.');
    series=cellfun(@(r) r.trace(:,column),runs,'UniformOutput',false);
    y=mean(cat(2,series{:}),2);
    plot(ax,0:numel(y)-1,y,'LineWidth',1.5,'DisplayName',sprintf('s = %g',s));
end
xlabel(ax,'Time step'); ylabel(ax,label);
legend(ax,'Location','best');
end
