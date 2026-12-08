function matlab_figures_c008()
% Publication figures for the locked C008 confirmatory result.
% Inputs/outputs are project-local and deterministic; no external code is loaded.
root = fileparts(fileparts(mfilename('fullpath')));
resultFile = fullfile(root, 'results', 'confirmatory_v2', 'confirmatory_method_rows.csv');
outDir = fullfile(root, 'figures', 'generated_matlab');
if ~isfile(resultFile)
    error('Missing result file: %s', resultFile);
end
if ~isfolder(outDir), mkdir(outDir); end
T = readtable(resultFile, 'TextType', 'string');
methods = ["proposed_robust", "closure_aware_low", "single_closure_point", "oracle"];
labels = ["Proposed robust", "Closure-aware low", "Single-closure point", "Oracle"];
viol = zeros(numel(methods),1); cost = zeros(numel(methods),1);
for i=1:numel(methods)
    idx = T.method == methods(i);
    viol(i) = mean(T.violation(idx));
    cost(i) = mean(T.design(idx));
end
fig = figure('Color','w','Position',[100 100 1200 520]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile;
b = bar(viol,0.65,'FaceColor',[0.18 0.43 0.67]);
ylim([0 0.55]); ylabel('Safety violation rate');
set(gca,'Color','w','XColor','k','YColor','k','GridColor',[0.82 0.82 0.82], ...
    'XTick',1:numel(labels),'XTickLabel',labels,'FontName','Arial','FontSize',10);
xtickangle(25); grid on; box on;
title('Held-out safety performance','Color','k');
nexttile;
b2 = bar(cost,0.65,'FaceColor',[0.82 0.38 0.20]);
ylim([0 0.40]); ylabel('Mean cooling action');
set(gca,'Color','w','XColor','k','YColor','k','GridColor',[0.82 0.82 0.82], ...
    'XTick',1:numel(labels),'XTickLabel',labels,'FontName','Arial','FontSize',10);
xtickangle(25); grid on; box on;
title('Paired design cost','Color','k');
exportgraphics(fig, fullfile(outDir,'F1_safety_cost_tradeoff.pdf'),'ContentType','vector');
exportgraphics(fig, fullfile(outDir,'F1_safety_cost_tradeoff.svg'),'ContentType','vector');
exportgraphics(fig, fullfile(outDir,'F1_safety_cost_tradeoff.png'),'Resolution',240);
close(fig);
end
