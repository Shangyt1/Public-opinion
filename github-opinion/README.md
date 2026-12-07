# Opinion dynamics with comment section feedback

MATLAB R2024a is the reference environment. Statistics and Machine Learning Toolbox
provides random sampling and confidence intervals. The HK comparison and the two
ablation scripts use Parallel Computing Toolbox. The joint sensitivity runner can
also use it when available.

## Repository layout

- `main_experiments/` runs the main model and produces the two main plots.
- `sensitivity_analysis/` contains one-factor and joint-threshold experiments.
- `model_comparison/` contains the HK comparisons.
- `ablation_experiments/` contains the two ablation experiments.
- `shared/` contains functions used by multiple experiments.

## Inputs and output

From this repository folder in MATLAB, run `addpath(genpath(pwd))`.
Set \`OPINION_DATA_DIR\` to a separate folder
containing the network data below and \`OPINION_RESULTS_DIR\` to a separate output
folder. If unset, the defaults are the sibling folders \`opinion-data\` and
\`opinion-results\`. The source folder contains no input datasets, results, or checkpoints.

- \`truefacebooknet.mat\` contains the Haverford76 Facebook adjacency matrix \`A\`.
- \`BA-11-101.mat\` contains the fixed BA adjacency matrix \`A\` used for the paper.
- The fully connected network is generated directly.
- The joint sensitivity experiment can optionally use the three original Facebook
  archives \`FA-50-0.mat\`, \`FA-50-0.4.mat\`, and \`FA-50-0.8.mat\` to reproduce
  the paper's archived-baseline protocol. The default simulates all combinations anew.

## Main experiment and figures

Set the second argument to the number of repeats. The same entry point supports
\`"facebook"\`, \`"ba"\`, and \`"full"\`.

\`\`\`matlab
run_main_experiment("facebook",1,0.8,[0.46 0.47],RecordTimeSeries=true);
run_main_experiment("facebook",50,[0 0.4 0.8],0:0.01:1);
run_main_experiment("ba",20,0.8,unique([0:10:100,5:30])/100);
run_main_experiment("full",20,0.8,unique([0:10:100,45:65])/100);

[~,out] = opinion_paths();
plot_polarization_extremity(fullfile(out,"main_facebook_50rep.csv"),0.8,true);
plot_media_opinion_climate(fullfile(out,"main_facebook_1rep.mat"),0.8,[0.46 0.47],"perceived");
\`\`\`

The main runner pairs initial opinions and update schedules across conditions
within each repetition. It produces newly simulated results. The original
archived Facebook run used a separate random initialization history, so exact
values for published individual runs should be taken from the archived data.
The plotting flag selects the rounded polarization convention used in the
archived Facebook analysis. The media plot accepts `"climate"` for the media opinion climate and
`"perceived"` for the selected individuals' mean normalized media score.

## Parameter sensitivity

\`\`\`matlab
run_one_factor_sensitivity("Epsilon");  % Also Tau, Mu, or MediaWeight
run_joint_threshold_sensitivity();    % All nine combinations, 20 repeats
run_joint_threshold_sensitivity(false,20,true); % Paper's archived baseline
\`\`\`

The one-factor runner uses 10 repeats, three media stances, a 0.05 attention grid
and a 1,000-step limit by default. It pairs the random inputs across parameter
levels. It uses the separate update rule in the archived one-factor script.
The joint runner uses the proposed-model kernel and saves each repetition and
pointwise summary intervals.

## HK comparison and ablations

\`\`\`matlab
run_classical_model_comparison("media_scan",50);
run_classical_model_comparison("attention_scan",50);
run_classical_model_comparison("proposed_media_s06",50); % Additional scan
run_classical_model_comparison("hk_fixed",50);           % Fixed vs feedback at m0=0.8
run_feedback_ablation_50rep_parallel;
run_selectivity_ablation_50rep;
\`\`\`

The feedback ablation supplies the full-model baseline and random seed for the
paired selective-expression ablation. Run it first. Changes to experiment
settings should use a fresh output directory if they make existing checkpoints
incompatible.
