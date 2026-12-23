# MLC_toolbox

Build multi-label classifiers from ordered MATLAB or GNU Octave stages. [Sample.m](Sample.m) compares BR, KernelBR and BalancedBR on all five stored Enron folds. The default benchmark requires only this checkout. It does not call FastXML, LIBSVM, LIBLINEAR or a MEX file.

[Automatic calibration](#automatic-decision-calibration) · [Reproduce](#reproduce) · [Toolbox paper](https://arxiv.org/abs/1704.02592) · [Citation and BibTeX](#citation)

## Start here

A standard Git clone is sufficient. Run from the repository root. Recursive clones skip the optional FastXML `Tools` submodule. The original import recorded its commit without an upstream URL. The toolbox leaves that URL empty and skips automatic updates in [.gitmodules](.gitmodules). The legacy FastXML examples that use `Tools` require a separately verified copy.

~~~matlab
Sample
[mu,se,V,info] = mlc_run('flags');
disp(info.metrics)
disp(info.methods)
~~~

Use a cell array to name one pipeline and place it inside the outer cell array of methods. For instance, this compares five methods on the same rows.

~~~matlab
o = struct();
o.methods = {'BR','KernelBR','MLKNN',{'PCA','rCC'},{'CLMLC','BR'}};
o.storePredictions = true;
o.storeScores = true;
[mu,se,V,info] = mlc_run('scene',o);
pred = info.predictions{2,1};
scores = info.scores{2,1};
~~~

Inputs to the classifiers are N × D features and **N × L labels**. Packaged MAT files and [read_Data](function/util/read_Data.m) store labels as **L × N**. The runner transposes exactly once at the boundary. Returned scores and decisions use one row per example. Set the storage options only when these matrices are needed.

- `mu` and `se` have one column per method. Row 1 is mean seconds per split for training and prediction, including the decision rule. Other rows are named by `info.metrics`. Use `info.trainSeconds`, `info.testSeconds` and `info.evalSeconds` to time the stages separately. Evaluation time is excluded from row 1.
- `V` is metrics × splits × methods, in trial-major order. The reported standard error is descriptive across splits. A single fixed test split gives NaN. Set `o.metrics='core'` to compute only exact match, Hamming score, Macro-F1 and Micro-F1.
- `o.folds` defaults to 5. The supplied 3-, 5- and 10-fold indices have ten trials. Choose columns with `o.trials=[1 2]`. The default is trial 1. Use `o.splitSeed` to request newly generated folds. Unindexed files use seed 17 by default. `o.seed` controls estimator seeds separately and defaults to 17. Changing the method order leaves the split and method seeds unchanged.
- Image uses its predefined 400/200 split. A fold ID of zero denotes a training-only row. Ignore these rows in stored predictions. Scores there are NaN. The fixed split cannot be shuffled. On a named dataset, pass `o.foldId = info.fold` to reuse saved partitions or provide a logical test mask. Omit `splitSeed` and index the supplied columns starting at trial 1.
- For custom data, pass `struct('data',X,'target',Y','indices',ids)` as the first argument, where Y is N × L with 0/1 or −1/+1 labels. Use one encoding throughout. Mixed −1/0/+1 targets are rejected. Supply one column of consecutive fold IDs per trial or a single 0/1 train/test indicator.

## Fit, reuse and customize

~~~matlab
addAllpath
[X,Y,ids] = read_Data('enron',5);
te = ids(:,1)==1;
A = X(~te,:);
B = Y(:,~te)';
m = SetALLParams(struct('name',{{'KernelBR'}}));
m.param{1}.maxCenters = 512;
m.param{1}.batchSize = 128;
model = MLC_train(A,B,m);
[scores,timing,H] = MLC_test(A,B,X(te,:),model,m);
result = Evaluation(Y(:,te)',scores,H);
~~~

The first two outputs of the training and testing wrappers retain their legacy meaning. The optional third test output is a binary decision matrix. KernelBR, BalancedBR and the paper adapters use their fitted decisions by default. An explicit `m.th` overrides this behavior. Keep the original training inputs available for pipelines that use neighbors, clusters or centering.

~~~matlab
m = SetALLParams(struct('name',{{'PCA','BR'}}));
m.param{1}.dim = 'numF*0.5';
m.base = struct('name','ridge','param',struct('lambda',0.1));
m.th = struct('type','SCut','param',0.5);
[results,scores,pred] = conductExpriments(m,1,5,'enron');
disp(results{1}{1})
~~~

[conductExpriments](conductExpriments.m) keeps the original spelling and nested cell outputs. Numeric dimensions and simple single-operation expressions such as `numF*0.5` or `numL/2` are supported for PCA and OPLS. Use explicit numbers for more complex expressions. In the runner, pass configured method structs as cells in `o.methods`.

## Automatic decision calibration

Use `AutoGCV` to choose a cutoff policy inside each training fold. It is an optional extension. The default comparison still uses BR and KernelBR.

~~~matlab
[mu,se,V,info] = mlc_run('yeast',struct('methods',{{'AutoGCV'}}));
d = info.decision{1,1};
disp(d.strategy)
disp(d.strategyNames)
disp(d.strategyUtility)
~~~

AutoGCV keeps GuardGCV's continuous scores, ridge penalty, F-beta and set bonus. It checks rare-label evidence and uses a second three-way comparison to select one of three policies for common labels. No external tuner or separate validation file is needed.

| Policy | Which common labels can receive extra predictions? |
|---|---|
| `guarded` | None. Keep the support-adjusted thresholds. |
| `under` | Labels with fewer predicted than observed positives before support balancing. |
| `all` | Every eligible common label. |

<details>
<summary>Calibration rules and safeguards</summary>

- **Rare labels.** A rare label has 1–20 positives in the full training fold. When the best pooled rare F1 on the calibration grid is zero or below one sixth of the initial pooled Micro-F1, disable threshold sharing across empty score intervals. First apply the usual evidence check for recovering positives. If a label still has only false positives, use the first higher grid cutoff that removes them all, when available. See [br_tail_cuts](function/MLCbase/BR/br_tail_cuts.m) and `d.raisedRareLabels`.
- **Common labels.** Consider nonconstant calibration labels with over 20 full training positives. A selected cutoff above half the pooled calibration Micro-F1 moves halfway toward that value. This uses the counts after rare calibration and before support balancing. Extra predictions preserve the nonempty fallback. Frequent sets still compete using the original margins.
- **Selection.** [br_joint_fit](function/MLCbase/BR/br_joint_fit.m) refits thresholds, set counts and the count tolerance on two groups and scores the third, rotating through the bounded training sample of up to 4,096 rows. It holds the score map, beta and bonus fixed. Each internal fit excludes its validation rows from label counts. Utility weights exact match, Hamming score, Macro-F1 and Micro-F1 by 2, 1, 2 and 4. Ties favor the first policy in the table. These utilities are for selection. Evaluate generalization on separate outer test rows.
- **Small samples.** With fewer than 12 usable calibration rows the joint stage is skipped and `info.decision{fold,method}` is empty. Custom GuardGCV pipelines can enable this search with `joint.auto=true`.

</details>

### Paired validation

[Trial 8](tests/auto_results.csv) compares four methods on the same 150 folds of 30 datasets. We inspected trial 8 after fixing the rules. These are different partitions of familiar datasets. The three reference methods ran at [5eb15d0](https://github.com/futuresun912/MLC_toolbox/tree/5eb15d00166792c1de08b9c129cdeebd99455a44). Each of the first four scores averages folds within datasets, then weights datasets equally. Rare precision and recall pool counts across folds and datasets.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 | Rare precision | Rare recall |
|---|---:|---:|---:|---:|---:|---:|
| F1GCV | 0.19037 | 0.94134 | 0.31182 | 0.51743 | 0.48043 | 0.06693 |
| SetGCV | 0.19584 | 0.94160 | 0.32206 | 0.51560 | 0.48268 | 0.06677 |
| GuardGCV | 0.19440 | 0.94171 | 0.32198 | 0.51722 | 0.44012 | 0.07288 |
| AutoGCV | 0.19376 | 0.94085 | 0.32186 | 0.51863 | 0.47609 | 0.07238 |

AutoGCV had the highest mean Micro-F1 in each of the three comparisons. In trial 8 it gained 0.141 percentage points over GuardGCV (23 datasets up, 4 tied, 3 down) and 0.120 points over F1GCV. Combining the Corel16k variants and RCV1 subsets into one mean each reduced the gain over GuardGCV to 0.079 points. AutoGCV selected `guarded`, `under` and `all` on 23, 16 and 111 folds respectively.

The rare-label change removed 79 false positives and lost three true positives compared with GuardGCV. All of that count change came from CAL500 and Corel5k. Rare recall remains low. GuardGCV retained a slightly higher mean Macro-F1 and Hamming score, and SetGCV led on exact match. Use validation data to pick a different preset if those measures matter more.

Across trials 1, 7 and 8, all 11 ranking metrics matched on all 451 paired splits. Trial 1 informed development and includes Image's one fixed split. For trials 1 and 7 the [summary function](tests/summarize_auto.m) joins the new results to [F1GCV](tests/f1_results.csv), [SetGCV](tests/set_results.csv) and [GuardGCV](tests/guard_results.csv) by dataset, partition and fold. Run `addpath('tests')` followed by `summary = summarize_auto();` to verify the pairs and print the three comparisons.

[Timing](tests/auto_timings.csv) on 11 datasets gave 5.970 s for GuardGCV and 6.688 s for AutoGCV (+12.0%). All 677,089 continuous scores matched. We used trial 1, fold 1, Octave 9.4.0 and a single BLAS thread. After warm-up we alternated methods and summed per-dataset medians of four fit-plus-predict runs. Machine load affects timing.

## Reference methods and benchmarks

<details>
<summary>BalancedBR, GuardGCV, SetGCV and earlier GCV presets</summary>

## Calibrated binary relevance

Use `BR` for a fast linear reference. `KernelBR` chooses a single cutoff by Micro-F1. The optional [BalancedBR](function/MLCbase/BR/BalancedBR_train.m) also accounts for label support and gives precision more weight. It is a toolbox extension. The two-method default of `mlc_run` is unchanged.

~~~matlab
o = struct('methods',{{'KernelBR','BalancedBR'}},'trials',[1 2]);
[mu,se,V,info] = mlc_run('scene',o);
% Reuse the same two partitions on a separate call
o.foldId = info.fold;
o.methods = {'BR'};
[linear,~,~,check] = mlc_run('scene',o);
assert(isequal(check.fold,info.fold))
~~~

- When binary features have fewer columns than training rows and at most 2,048 columns, BalancedBR normalizes each row, adds an intercept and fits multi-output ridge with penalty `min(6,max(1,0.5*N/D))`. Other designs use KernelBR's feature map. Set `maxLinear=0` to force that map.
- For either map, the fit estimates leave-one-response-out scores on the training rows. A pooled cutoff and one cutoff per label maximize F-beta on a grid from 0.05 to 0.65 in steps of 0.01. Ties favor higher cutoffs. With `s` training positives the local weight is `shrink*s/(s+rareCount)`, or zero if no candidate recovers a positive. The defaults are `beta=0.85`, `shrink=0.5` and `rareCount=20`. Calibration precedes the nonempty safeguard and never uses held-out labels. Ranking metrics use the original scores.
- To change these settings, use `addAllpath`, then `m=SetALLParams(struct('name',{{'BalancedBR'}}))`, edit `m.param{1}` and pass `o.methods={m}`. Keep tuning inside the training data. Terminal classifiers such as BR cannot be followed by another classifier in the same pipeline.

## Choosing between set accuracy and Micro-F1

### GuardGCV for Micro-F1 and rare labels

Use `GuardGCV` to recover some of the Micro-F1 lost by SetGCV while retaining much of its exact-match and Macro-F1 gains. For a custom pipeline, start with the SetGCV settings below and set `joint.guard=true`. The default methods and existing presets are unchanged.

~~~matlab
o = struct('methods',{{'F1GCV','SetGCV','GuardGCV'}},'trials',7,'storeScores',true);
[mu,~,~,info] = mlc_run('yeast',o);
assert(isequaln(info.scores{2},info.scores{3}))
~~~

GuardGCV uses the same beta, bonus and continuous scores as SetGCV. Three rules apply **after** the utility search, using only the outer training partition.

- [Common labels](function/MLCbase/BR/br_support_cuts.m) require extra true positives when lowering a cutoff. The precision of the newly admitted predictions must reach both half the label's F1 and one quarter of pooled Micro-F1 on the calibration sample. If needed, move back toward the original cutoff until the conditions hold, or cancel the change.
- [Rare labels](function/MLCbase/BR/br_tail_cuts.m) with 1–20 training positives can also move toward the pooled rare-label cutoff across a gap containing no calibration scores. This extra move preserves the independent calibration decisions. It can change predictions on new rows.
- [Label sets](function/MLCbase/BR/br_set_decode.m) use the sum of corrected scores as a linear estimate of label count. If the proposed set falls short of the estimate by more than 1.25 times the training calibration RMSE of the count, retain the independent predictions. When active, the fitted tolerance is in `info.decision{fold,method}.countTolerance`.

[Fold results](tests/guard_results.csv) cover 451 splits and include both trial 7 baselines run at [d8b85cc](https://github.com/futuresun912/MLC_toolbox/tree/d8b85ccffdd4c214ac585f4652404469fad95155). Trials 1 and 6 reuse the [F1GCV](tests/f1_results.csv) and [SetGCV](tests/set_results.csv) results below. Trial 1 informed development and includes Image's only split. We compared trial 7 after freezing the rules, using different partitions of the same 30 datasets. Means weight datasets equally after averaging folds. Rare metrics skip folds without eligible labels.

| Trial | Preset | Exact match | Macro-F1 | Micro-F1 | Rare Macro-F1 | Rare Micro-F1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | F1GCV | 0.20248 | 0.32293 | 0.52199 | 0.08440 | 0.14236 |
| 1 | SetGCV | 0.20831 | 0.33266 | 0.52026 | 0.08498 | 0.14290 |
| 1 | GuardGCV | 0.20674 | 0.33251 | 0.52181 | 0.09124 | 0.14982 |
| 6 | F1GCV | 0.19066 | 0.31218 | 0.51785 | 0.08669 | 0.14330 |
| 6 | SetGCV | 0.19626 | 0.32242 | 0.51616 | 0.08645 | 0.14284 |
| 6 | GuardGCV | 0.19425 | 0.32235 | 0.51756 | 0.09215 | 0.14823 |
| 7 | F1GCV | 0.19201 | 0.31047 | 0.51745 | 0.06885 | 0.12441 |
| 7 | SetGCV | 0.19698 | 0.32056 | 0.51536 | 0.06893 | 0.12404 |
| 7 | GuardGCV | 0.19519 | 0.32073 | 0.51694 | 0.07512 | 0.12997 |

In trial 7, GuardGCV improved Micro-F1 over SetGCV on 27 of 30 datasets. It recovered 75.6% of the mean Micro-F1 gap to F1GCV and kept 63.9% of the exact-match gain over F1GCV. Exact match fell on 24 datasets relative to SetGCV. Macro-F1 rose slightly on average but fell on 17 datasets, including CAL500 and Yeast. All 11 ranking measures matched across all 451 splits.

Rare Micro-F1 rose on 9 of 21 eligible datasets and tied on the rest. Pooling rare-label counts across trial 7, GuardGCV found 417 of 6,149 positives versus 380 for SetGCV, with 120 extra false positives. Pooled precision fell from 47.44% to 43.53%. Choose a preset on training or validation data according to the costs of missed and extra labels.

[Timing check](tests/guard_timings.csv) on 11 datasets gave 8.871 s for SetGCV and 9.188 s for GuardGCV (+3.6%). All 677,089 scores matched. We timed training and prediction on trial 1, fold 1 in a single Octave 9.4.0 process with one BLAS thread. After warm-up, we alternated method order and summed per-dataset medians of four runs. Machine load affects timings.

### SetGCV for exact match

~~~matlab
o = struct('methods',{{'F1GCV','SetGCV'}},'trials',6,'storeScores',true);
[mu,~,~,info] = mlc_run('yeast',o);
assert(isequaln(info.scores{1},info.scores{2}))
d = info.decision{1,2};
disp(d.raisedLabels)    % Higher thresholds in the last calibration step
disp(d.loweredLabels)   % Lower thresholds in that step
~~~

SetGCV starts with the F1GCV configuration below and sets `joint.weights=[2 1 2 4]` and `joint.balanceSupport=true`. This doubles the weight on exact match in the three-way decision search. After the F1 and rare-label steps, [support calibration](function/MLCbase/BR/br_support_cuts.m) compares predicted positives with observed positives in the training calibration sample. It only changes nonconstant labels with more than 20 positives in the full training fold.

- **Too few predictions.** The target is the observed positive count times `min(.75,2*sqrt(density))`, where density is the fraction of positive label entries. Try the highest grid cutoff reaching this target, or the lowest cutoff if none reaches it. Require extra true positives, no decrease in per-label F1 and a minimum precision on the added predictions.
- **Too many predictions.** For predicted count `v` and observed count `s`, try raising the cutoff by `.2*(v-s)/(v+s)`, rounded to the calibration grid. Accept only if it reduces the count, preserves pooled F1 for that move and costs at most 0.05 in per-label F1.

These checks use independent calibration decisions before the nonempty and set rules. The change in search weights can affect any label. There is no guarantee on test performance.

#### Paired comparison with F1GCV

[Per-fold data](tests/set_results.csv) contain SetGCV on 451 splits and the trial 6 F1GCV reference from [961acd6](https://github.com/futuresun912/MLC_toolbox/tree/961acd6148f9800dff33d8ee51c27a45c4ae2a55). Trials 1 and 5 reuse [earlier F1GCV results](tests/f1_results.csv). Trial 1 informed development. Trial 6 evaluates the frozen rule on different partitions of the same 30 datasets. Image has one fixed split in trial 1 only. The table averages folds within datasets and weights datasets equally.

| Trial | Preset | Exact match | Macro-F1 | Micro-F1 | Hamming score | Label AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | F1GCV | 0.20248 | 0.32293 | 0.52199 | 0.93806 | 0.82305 |
| 1 | SetGCV | 0.20831 | 0.33266 | 0.52026 | 0.93876 | 0.82305 |
| 5 | F1GCV | 0.18868 | 0.31294 | 0.51734 | 0.94086 | 0.82292 |
| 5 | SetGCV | 0.19342 | 0.32359 | 0.51522 | 0.94079 | 0.82292 |
| 6 | F1GCV | 0.19066 | 0.31218 | 0.51785 | 0.94171 | 0.82289 |
| 6 | SetGCV | 0.19626 | 0.32242 | 0.51616 | 0.94182 | 0.82289 |

In trial 6, SetGCV improved exact match on 22 datasets and Macro-F1 on 27. Micro-F1 fell on 23. Rare Macro-F1 moved from 0.08669 to 0.08645 across the 22 eligible datasets. CAL500 and Yeast gained 1.02 and 1.06 percentage points in Macro-F1. Exact match stayed at zero on CAL500 and fell by 0.17 points on Yeast. Combining the ten Corel16k variants into one group and the five RCV1 variants into another gave gains of 0.47 points in exact match and 0.96 in Macro-F1 across 17 groups. Micro-F1 fell by 0.10 points. All 11 ranking measures and selected penalties matched on every split.

#### Calibration and fit time

The kernel fit reuses the selected Cholesky solve. Tall sparse linear fits can reuse the triangular inverse from GCV. Small validation grids share score and fallback calculations across beta and bonus choices. Larger grids stream the candidates. The calibration steps pass the updated counts forward to avoid scanning the same scores again.

[Calibration only](tests/calibration_timings.csv) used identical leave-one-response-out inputs across 15 datasets. F1GCV fell from 3.450 s to 2.867 s (16.9% less time, faster on 13 datasets). SetGCV took 2.991 s. [Training plus prediction](tests/set_timings.csv) covered 11 datasets. F1GCV fell from 4.626 s to 4.459 s (3.6% less time, faster on 9). All 677,089 decisions and continuous scores matched the previous F1GCV implementation. SetGCV took 4.593 s.

Both timing experiments used trial 1, fold 1, GNU Octave 9.4.0 and one BLAS thread. We rotated the three variants after warm-up and summed per-dataset medians of three runs. Shared CPU load can affect these measurements. The larger accuracy experiments ran concurrently and should not be used for timing.

## Keeping JointGCV rankings while tuning F1

Use the optional `F1GCV` preset to adjust binary decisions with the same scores as `JointGCV`. The default methods and earlier presets are unchanged.

~~~matlab
o = struct('methods',{{'JointGCV','AdaptiveGCV','F1GCV'}},'storeScores',true);
[mu,~,~,info] = mlc_run('CAL500',o);
assert(isequaln(info.scores{1},info.scores{3}))
disp(info.decision{1,3}.f1Labels)         % Common labels with adjusted cutoffs
disp(info.decision{1,3}.adjustedLabels)   % Rare labels with lower cutoffs
~~~

F1GCV keeps the full residual correction and borrows AdaptiveGCV's squared support weights and rare-label rule. After the beta and bonus search, [common-label calibration](function/MLCbase/BR/br_f1_cuts.m) considers labels with more than 20 training positives. For a baseline F1 of `f`, the sign of `2 ΔTP − f ΔPredicted` gives the direction of change in F1. We require a positive pooled gain and maximize the average of the pooled and per-label gains. Each cutoff moves at most one quarter of the distance to the selected grid point, scaled by `support/(support+20)`. Both the pooled and combined gains are checked again at this exact cutoff. The rare-label rule then uses the updated baseline. These checks apply to independent calibration decisions before the nonempty and label-set rules. They cannot guarantee test-set gains.

To reproduce the preset with a BalancedBR configuration, use the JointGCV penalty grid and shrinkage, then set `joint=br_joint_options(true)`, `joint.adaptive=false` and `joint.f1Blend=.25`. Use zero to turn off only the common-label adjustment.

### Paired trials

[Fold results](tests/f1_results.csv) add F1GCV for all 451 splits and both reference methods for trial 5, run at [8d16941](https://github.com/futuresun912/MLC_toolbox/tree/8d16941f7a0c92c114bfa0ee1d9a26d94cacfc3e). Trials 1 and 4 reuse [published baselines](tests/adaptive_results.csv) and informed development. Trial 5 uses other partitions of the same 30 datasets after the decision rule was fixed. Image appears only in trial 1. We average within each dataset before taking equal-weight means. Rare scores exclude folds without labels having 1–20 outer-training positives.

| Trial | Preset | Rare Macro-F1 | Rare Micro-F1 | Macro-F1 | Micro-F1 | AUC | Exact | Hamming |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | JointGCV | 0.07020 | 0.11539 | 0.31944 | 0.52061 | 0.82305 | 0.20241 | 0.93796 |
| 1 | AdaptiveGCV | 0.08416 | 0.14181 | 0.32264 | 0.52133 | 0.82277 | 0.20257 | 0.93850 |
| 1 | F1GCV | 0.08440 | 0.14236 | 0.32293 | 0.52199 | 0.82305 | 0.20248 | 0.93806 |
| 4 | JointGCV | 0.05913 | 0.09992 | 0.30947 | 0.51676 | 0.82210 | 0.19173 | 0.94095 |
| 4 | AdaptiveGCV | 0.07246 | 0.12248 | 0.31119 | 0.51622 | 0.82183 | 0.19307 | 0.94151 |
| 4 | F1GCV | 0.07072 | 0.12110 | 0.31254 | 0.51760 | 0.82210 | 0.19046 | 0.94105 |
| 5 | JointGCV | 0.07121 | 0.11217 | 0.31048 | 0.51613 | 0.82292 | 0.18994 | 0.94078 |
| 5 | AdaptiveGCV | 0.07876 | 0.13255 | 0.31241 | 0.51615 | 0.82268 | 0.19002 | 0.94089 |
| 5 | F1GCV | 0.08169 | 0.13509 | 0.31294 | 0.51734 | 0.82292 | 0.18868 | 0.94086 |

All 11 ranking measures matched JointGCV on every split. On trial 5, Micro-F1 improved on 23 datasets, tied on 1 and fell on 6 relative to JointGCV. 22 datasets contributed rare-label measures. Rare Micro-F1 improved on 10 and tied on 12. Exact match fell on 19 of 30 datasets. AdaptiveGCV retained higher mean rare F1 in trial 4. Grouping all Corel16k variants together and all RCV1 variants together still yielded higher trial 5 Micro-F1 for F1GCV (0.62512 vs 0.62408 for JointGCV across 17 groups).

The joint search bins small validation folds together and evaluates small bonus grids in one batch. Larger grids use the streaming path. The kernel fit reuses landmark columns when the saved Gram fits the memory budget. The linear fit restricts leverage calculations to the calibration sample and scores sparse test rows one column at a time after transposition.

[Timings](tests/f1_timings.csv) compare the same JointGCV method before and after these changes on 11 datasets. Fit plus prediction decreased by 20.5% (8.73 s to 6.95 s) with speedups on 8 datasets. CPU time decreased by 20.2%. All 677,089 decisions matched with a maximum absolute score difference of 0. The separate F1GCV preset took 7.12 s. The experiment used trial 1, fold 1 in a single Octave 9.4.0 process with one BLAS thread. We rotated the three methods after warm-up and summed the per-dataset medians of three runs. Shared CPU load affects timing.

## Learning from related labels

Try `JointBR` for Micro-F1 and exact match, or `JointGCV` for Macro-F1 and label AUC. Both are optional `mlc_run` presets that use the BalancedBR fitter. The original defaults and the paper implementations are unchanged.

~~~matlab
o = struct('methods',{{'BalancedBR','GCVBR','JointBR','JointGCV'}});
[mu,se,V,info] = mlc_run('scene',o);
d = info.decision{1,3};       % First outer fold, JointBR
disp([d.beta d.bonus])
disp(d.utility)               % Rows follow d.betas, columns follow d.bonuses
~~~

1. **Correct the scores.** On the outer training fold, fit a ridge regression to the residuals of the base leave-one-response-out predictions. Use each selected label score and its positive excess over 0.2 as inputs. Up to 128 labels with the largest minority counts provide context. All labels are predicted. The correction has an unpenalized intercept and ridge penalty 10. This step can change rankings. JointGCV first selects the base ridge penalty by GCV and uses `shrink=0.75`. JointBR keeps the fixed base penalty and `shrink=0.5`.
2. **Calibrate decisions.** Try F-beta cutoffs with beta in `[.85 .75 .95]` and label-set bonuses in `[0 .25 .5 1]`. Score candidates by a weighted average of exact match, Hamming score, Macro-F1 and Micro-F1 with weights `[1 1 2 4]`. For each of three validation groups, fit thresholds and count label sets on the remaining calibration examples. The score maps stay fixed, with a leave-one-out correction for the residual fit conditional on its inputs. The utility grid is an internal selection criterion. Use outer folds for performance estimates.
3. **Allow new combinations.** Up to 64 training label sets seen at least twice can compete with independent thresholding. A set earns its bonus times the square root of its frequency. Flipping a label costs its absolute threshold margin multiplied by `max(1,(mean(support)+1)/(support+1))`. A pattern must beat the unconstrained threshold solution. Otherwise keep the usual decisions, including the nonempty safeguard. A zero bonus disables replacement. This step preserves the continuous scores.

The base fit uses every training row. A reproducible sample of at most 16,384 rows limits the extra score buffer to 64 MiB. The decision search evaluates up to 4,096 of these rows, with a smaller cap for many labels. If fewer than 12 calibration rows fit, the model retains ordinary F-beta calibration and `info.decision` is empty for that split. To adjust [the options](function/MLCbase/BR/br_joint_options.m), configure the underlying model directly.

~~~matlab
addAllpath
m = SetALLParams(struct('name',{{'BalancedBR'}}));
m.param{1}.joint = br_joint_options();
m.param{1}.joint.weights = [1 4 1 2];  % Put more weight on Hamming score
% m.param{1}.joint.maxSets = 0;        % Disable label-set bonuses
% m.param{1}.joint.maxContext = 0;     % Disable residual correction
[mu,~,~,info] = mlc_run('scene',struct('methods',{{m}}));
~~~

### Three paired trials

[Joint results](tests/joint_results.csv) include both new presets on all 451 splits. [Earlier results](tests/gcv_results.csv) supply the two baselines for trials 1 and 2. Trial 3 includes the baselines and component comparisons. Each dataset contributes equally after averaging folds. Trial 1 includes Image's fixed split. Trials 2 and 3 repartition the same 30 other datasets. Some first-trial folds informed development. These results measure sensitivity to partitions on familiar datasets.

| Trial | Preset | Exact match | Hamming score | Macro-F1 | Micro-F1 | Label AUC | Average precision |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | JointBR | 0.20183 | 0.93936 | 0.31246 | 0.52242 | 0.81577 | 0.59396 |
| 1 | JointGCV | 0.20241 | 0.93796 | 0.31944 | 0.52061 | 0.82305 | 0.59549 |
| 2 | JointBR | 0.19064 | 0.94123 | 0.30151 | 0.51710 | 0.81444 | 0.58638 |
| 2 | JointGCV | 0.19021 | 0.94057 | 0.30933 | 0.51609 | 0.82304 | 0.58811 |
| 3 | BalancedBR | 0.17588 | 0.94149 | 0.29167 | 0.50836 | 0.80668 | 0.57881 |
| 3 | GCVBR | 0.17337 | 0.93989 | 0.30211 | 0.50989 | 0.81517 | 0.58126 |
| 3 | JointBR | 0.19107 | 0.94205 | 0.30170 | 0.51788 | 0.81374 | 0.58659 |
| 3 | JointGCV | 0.19070 | 0.94049 | 0.30933 | 0.51604 | 0.82238 | 0.58811 |

JointGCV improved all 15 dataset means over GCVBR in each trial. Exact match improved on 26/31, 25/30 and 26/30 datasets. Gains varied by task. In trial 1, Micro-F1 fell by 0.02492 on Image. JointBR improved 15, 14 and 15 means relative to BalancedBR. Its Hamming score was lower on 20, 19 and 20 datasets respectively, despite a higher mean in trials 1 and 3. See the GCV section below for the first two baseline trials.

In trial 3, `Context` adds only the residual correction to BalancedBR. Micro-F1 rose from 0.50836 to 0.51618. `Tuned` also selects beta, raising Macro-F1 from 0.29562 to 0.30203. Allowing label-set bonuses in JointBR raised exact match from 0.17654 to 0.19107 (26 wins, 4 ties), with Micro-F1 changing from 0.51793 to 0.51788. All 11 ranking measures agreed across these three variants on every split.

On the [first split of nine datasets](tests/joint_timings.csv), fit and prediction took 4.98 s for BalancedBR, 6.71 s for GCVBR, 5.96 s for JointBR and 8.55 s for JointGCV. We rotated the four methods after warm-up, then summed per-dataset medians over four runs. This separate timing check used a single GNU Octave 9.4.0 process with one BLAS thread. Full benchmark jobs ran concurrently. Use their times only as a guide.

## Adaptive calibration for rare labels

`AdaptiveGCV` uses the same base fit and penalty grid as JointGCV. It is optional. Use it when recovering infrequent labels is important, and compare ranking scores if they drive your application.

~~~matlab
o = struct('methods',{{'JointGCV','AdaptiveGCV'}});
[mu,se,V,info] = mlc_run('CAL500',o);
d = info.decision{1,2};
disp(d.contextWeight)       % 0 keeps the base scores, 1 uses the full correction
disp(d.adjustedLabels)      % Label indices with a lower cutoff
~~~

- **Adapt the correction.** Let E be the training residuals and D the leave-one-out residual predictions conditional on the base scores. The pooling weight minimizes `||E - a D||^2` for `0 <= a <= 1`. All labels share this weight. A zero weight skips the residual model at prediction time.
- **Protect less common labels.** The decision search squares the support multiplier in JointBR's label-set rule, increasing the cost of reversing a low-support decision. This affects both the search and prediction.
- **Recover rare positives.** After choosing beta and the label-set bonus, consider labels with 1–20 positives in the full training fold. Use the pooled rare-label F1 optimum as a lower bound for candidate cutoffs. Lower a cutoff only if it recovers a true positive, predicts no more positives than observed for that label in the calibration sample and preserves the original calibration Micro-F1. This last condition applies to independent threshold decisions before nonempty and label-set rules. Test performance can move in either direction.

For independent controls, configure BalancedBR with `penaltyScales=[1 .25 .5 2 4 8]`, `shrink=.75` and `joint=br_joint_options(true)`. To disable each change separately, set `joint.adaptive=false`, `joint.supportPower=1` or `joint.tailSupport=0`. The original JointGCV preset uses all three of these settings.

### Paired validation and runtime

[Results by fold](tests/adaptive_results.csv) compare the previous JointGCV at [6160495](https://github.com/futuresun912/MLC_toolbox/tree/61604954bde91fa6f59d848a3738f3e7016c6968) with AdaptiveGCV. Trial 1 includes 31 datasets and informed development. Trial 4 uses fresh partitions of the same examples on 30 datasets. Image has only its fixed split. Metrics average folds within a dataset, then weight datasets equally. For the two rare-label measures, labels with a zero F1 denominator contribute zero. Folds without eligible labels have missing rare scores and are excluded from those two means.

| Trial | Preset | Rare Macro-F1 | Rare Micro-F1 | Exact | Hamming | Macro-F1 | Micro-F1 | AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | JointGCV | 0.07020 | 0.11539 | 0.20241 | 0.93796 | 0.31944 | 0.52061 | 0.82305 |
| 1 | AdaptiveGCV | 0.08416 | 0.14181 | 0.20257 | 0.93850 | 0.32264 | 0.52133 | 0.82277 |
| 4 | JointGCV | 0.05913 | 0.09992 | 0.19173 | 0.94095 | 0.30947 | 0.51676 | 0.82210 |
| 4 | AdaptiveGCV | 0.07246 | 0.12248 | 0.19307 | 0.94151 | 0.31119 | 0.51622 | 0.82183 |

Rare-label metrics cover 22 datasets (95 folds) in trial 1 and 23 (92 folds) in trial 4. In trial 4 rare Macro-F1 improved on 10 datasets, tied on 12 and fell on one. Overall Micro-F1 fell by 0.00054 and label AUC by 0.00027. On Image, trial 1 Micro-F1 rose from 0.63025 to 0.66388. The new preset is a toolbox extension developed after the original paper.

[Timing comparison](tests/adaptive_timings.csv) used the first split of 11 datasets, rotating three implementations over three runs after warm-up. Summed median fit times for the same JointGCV method changed from 10.24 s to 7.96 s. Fit plus prediction took 10.54 s before and 8.38 s after. All 677,089 binary decisions agreed. The maximum absolute score difference was 0. AdaptiveGCV took 7.35 s including prediction. Measurements used a single Octave 9.4.0 process with one BLAS thread on a shared CPU. Timing varies with data and load.

The linear path reuses the selected Cholesky solve and computes dense Gram matrices in blocks for overlapping sparse features. Kernel calibration skips unused leverage calculations when the score sample is capped and full diagnostics are omitted. The decision search reuses cumulative counts and label-set keys. Each bonus updates counts only for examples selected for replacement.

## Choosing a ridge penalty automatically

Use `GCVBR` to tune the base ridge penalty without learning label context. These presets run in MATLAB and GNU Octave with no Python dependency.

~~~matlab
o = struct('methods',{{'BalancedBR','GCVBR'}},'trials',[1 2]);
[mu,se,V,info] = mlc_run('enron',o);
disp(info.penalty)          % One row per outer split, one column per method
search = info.gcv{1,2};     % The first GCVBR fit
disp([search.penalties; search.loss; search.df])
~~~

The runner configures BalancedBR with penalty multipliers `[1 .25 .5 2 4 8]`, `beta=0.9` and `shrink=0.75`. Each outer training fold chooses one penalty for all labels by generalized cross-validation (GCV). With the training feature map fixed, it minimizes the squared Frobenius norm of the residuals divided by `n*(1-df/n)^2`, where `df` is the trace of the ridge smoother. Ties favor the first candidate. The search reuses the Gram matrix and feature–label cross-product for each Cholesky solve. It never forms an example-by-example smoother. The kernel path uses whitened landmark features. The chosen model then fits cutoffs from its training-only leave-one-response-out scores.

To isolate the effect of penalty selection with the original threshold settings, set only `penaltyScales`. The same configuration works with `MLC_train` and `MLC_test`. Leave the list empty for the original fixed penalty. Search diagnostics are available on the fitted model as `model.gcv` when a search is enabled.

~~~matlab
addAllpath
m = SetALLParams(struct('name',{{'BalancedBR'}}));
m.param{1}.penaltyScales = [1 .25 .5 2 4 8];
o = struct('methods',{{'BalancedBR',m}});
[mu,~,~,info] = mlc_run('scene',o);
~~~

### Paired validation

[All 602 method–split results](tests/gcv_results.csv) include the selected penalty, fit, prediction and evaluation times, and all 15 measures. Each dataset has equal weight after averaging its folds. Trial 1 has 31 datasets and 151 splits. Trial 2 uses another partition of the same examples for 30 datasets and 150 splits. Image has one fixed split. These comparisons cover the full presets, including their different cutoff settings. Fixed-parameter BalancedBR reproduced all 15 measures in the earlier [two-trial results](tests/balanced_results.csv) on all 301 splits.

| Trial | Preset | Exact match | Hamming score | Macro-F1 | Micro-F1 | Label AUC | Average precision |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BalancedBR | 0.18810 | 0.93879 | 0.30417 | 0.51441 | 0.80849 | 0.58653 |
| 1 | GCVBR | 0.18370 | 0.93696 | 0.31402 | 0.51566 | 0.81626 | 0.58888 |
| 2 | BalancedBR | 0.17643 | 0.94154 | 0.29229 | 0.50881 | 0.80747 | 0.57892 |
| 2 | GCVBR | 0.17271 | 0.93988 | 0.30200 | 0.51027 | 0.81602 | 0.58153 |

GCVBR improved the dataset means of 13 of the 15 measures in both trials. Mean exact match and Hamming score were lower. Macro-F1 improved on 23 of 31 datasets in trial 1 and 25 of 30 in trial 2. Micro-F1 rose on 17 and 19 datasets respectively, with the largest first-trial drop on Image (0.01417). Across both trials, GCVBR used **34.3% more fit and prediction time** in total. Choose a preset within the training data if you plan to report performance on a held-out test set.

### Speed with fixed parameters

Compared with [5b93350](https://github.com/futuresun912/MLC_toolbox/tree/5b93350954a06f5bcce921f3a91e446a40260a3c), tall sparse designs reuse a triangular inverse for blocked leverage calculations and multiply label weights by sparse columns during calibration. The kernel path uses smaller blocks when the training set exceeds the landmark count. The ranking code works with positive positions and shared tie boundaries.

- [BalancedBR training and prediction](tests/balanced_timings.csv) took 109.57 s before and 103.40 s after on the first split of each of the 31 datasets. We alternated the run order by dataset (1 for old first, 2 for new first). Twenty datasets ran faster. All 10,012,774 decisions agreed, with a maximum absolute score change of 2.73e-9.
- [Evaluation alone](tests/evaluation_timings.csv) took 8.05 s before and 7.22 s after, summing per-dataset medians of four alternating-order pairs after warm-up. All 465 fields agreed on the same first-split scores and decisions. Twenty-four datasets ran faster.
- All timings used GNU Octave 9.4.0 with one BLAS thread per worker on a shared CPU. Concurrent jobs can affect elapsed time.

</details>

<details>
<summary>Implementation notes and BR, KernelBR and BalancedBR results</summary>

## What changed

- KernelBR and its calibrated variants ignore constant continuous training columns even when roundoff leaves a nonzero standard deviation. A single constant continuous feature now gives an intercept-only map.
- BR shares a single multi-output ridge solve. The default penalty of 0.1 includes the intercept. Wide designs use a sample-space system. First-order rCC uses Schur complements for the added parent columns. Its default linear soft feedback can yield the same decisions as BR. Use explicit parent thresholds or sample subsets in ECC for different behavior.
- MLKNN uses blocked Euclidean neighbors. Its default type 2 averages 25 neighboring label vectors. Type 1 fits smoothed ML-kNN probabilities with leave-one-out counts. Training excludes the specific query index even when feature vectors repeat.
- PCA and OPLS work on the smaller Gram matrix. The native CLMLC pipeline fits OPLS, clusters examples and predicts groups of labels. Graph construction handles absent labels and spectral clustering uses the lowest Laplacian eigenvectors. Native CLMLC and the companion CLMLC_V13 preset are separate implementations.
- [KernelBR](function/MLCbase/BR/KernelBR_train.m) uses the [MLC_Matlab kernel implementation](https://github.com/futuresun912/MLC_Matlab/tree/77220c73b05eb8c7a7d0dc0bd5c2833d1ad0ef29/method/ProTrans) with up to 768 landmarks. The Micro-F1 cutoff is fitted by leaving out each training response with the training feature map fixed. Empty predictions get the highest active label only if every training row is nonempty. Saved models contain landmark features.
- [Evaluation](eval/Evaluation.m) ranks continuous scores. Earlier versions passed binary decisions to coverage, average precision, pair ranking and one-error. Changes to those definitions do not demonstrate classifier gains. Precision and nDCG cap k at the label count. Equal scores keep label order. Label AUC uses half credit for ties and excludes constant labels. Pair ranking requires a strictly higher score for the positive label and skips rows without both classes. Undefined AUC or pair ranking is NaN. Hamming and pair ranking are scores. Lower is better for coverage and one-error.
- [Thresholding](function/Threshold/Thresholding.m) supports strict SCut (`>`), RCut (top labels per row) and PCut (top rows per label). When counts are omitted, the last two derive them from training labels. PCut is batch-dependent.
- When scores and labels are both sparse and their combined nonzero count is below 5% of the matrix size, the evaluator ranks their union and counts omitted zeros. This preserves the ordering of ties at zero and negative scores. Dense scores retain the block algorithm.

## Paired benchmark

[Fold-level results](tests/benchmark_results.csv) cover 31 distinct datasets, 151 splits and 299,529 test rows per method for BR and KernelBR. Corel5k-sparse and tmc2007-500 duplicate other inputs and are counted once. For the 17 distinct datasets with stored indices, the first predefined five-fold trial is used. The eight remaining Corel16k variants and five RCV1 subsets use seed 17. Image keeps its official split. Means weight each dataset equally after averaging its folds.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 | Label AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| BR | 0.16147 | 0.93607 | 0.21366 | 0.36305 | 0.77771 | 0.55777 |
| KernelBR | 0.18026 | 0.93642 | 0.29979 | 0.50999 | 0.79924 | 0.58135 |
| BalancedBR | 0.18810 | 0.93879 | 0.30417 | 0.51441 | 0.80849 | 0.58653 |

[Two-trial results](tests/balanced_results.csv) compare KernelBR and BalancedBR on the same partitions. In the first trial BalancedBR improved the dataset mean of each of the 15 measures. It improved Hamming score on 29 of 31 datasets, exact match on 27 and Macro-F1 on 24. Micro-F1 rose on 16 and fell on 15, with the largest decline on Delicious (0.00968). Hamming score declined on CAL500 and tmc2007. Both kernel-based and calibrated variants exceeded the original linear BR's Micro-F1 on all 31 datasets.

**Second trial.** We kept the parameters fixed and used a different five-fold partition for each of the 30 datasets with multiple partitions. BalancedBR improved all 15 dataset means, with higher Hamming score on 26 and higher Micro-F1 on 14. Image has only one official split and is excluded. This checks sensitivity to partitions on the same examples.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 | Label AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| KernelBR | 0.16810 | 0.93947 | 0.28886 | 0.50463 | 0.79835 | 0.57390 |
| BalancedBR | 0.17643 | 0.94154 | 0.29229 | 0.50881 | 0.80747 | 0.57892 |

**Same-model timing.** KernelBR now rescales the constant direction of the landmark system to avoid repeated triangular solves on tall designs. It reverts to whitening for small penalties, short designs or poorly conditioned factors. Across all 151 first-trial splits, [paired fit and prediction](tests/kernel_timings.csv) totaled 307.84 s for [0d40c25](https://github.com/futuresun912/MLC_toolbox/tree/0d40c25a0e5257910f3ff07acb2d5cce6f378496) and 267.47 s for the updated solver (1.15×). 23 of 31 datasets ran faster. The two fits agreed on all 50,057,473 binary decisions. The maximum absolute score difference was 4.47e-09. Floating-point changes can affect rankings of near ties. Timings on a shared CPU are indicative and exclude loading and evaluation.

**Earlier linear comparisons.** The faster linear BR preserved all 50,057,473 decisions of [the original ridge BR](https://github.com/futuresun912/MLC_toolbox/tree/b8f081678669539c90b90ac78e957cb7c7306eec) using common inputs, splits and SCut.

On the first split of each of Flags, Emotions, CAL500, Scene, Yeast, Image and Enron, an alternating-order comparison measured 0.491 s → 0.195 s for ridge BR and 18.445 s → 0.454 s for ridge rCC. All 47,296 decisions per method agreed. Enron accounts for most of the chain speedup. Timings are indicative on a shared CPU with GNU Octave 9.4.0 and one BLAS thread per worker. The [paired timing rows](tests/ridge_timings.csv) include differences on small tasks.

</details>

## Companion research methods

Six additional presets use a local copy of [MLC_Matlab](https://github.com/futuresun912/MLC_Matlab/tree/77220c73b05eb8c7a7d0dc0bd5c2833d1ad0ef29). The optional [ML-FSDR](https://github.com/futuresun912/ML-FSDR/tree/ffa76a6277db0ca1812fea4a37d7855d706e9d15) example shares one ranking per outer training fold. Neither checkout is needed for Sample or the native test suite.

~~~matlab
o = struct();
o.paperRoot = '../MLC_Matlab';
o.methods = {'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
[mu,se,V,info] = mlc_run('flags',o);

addpath('../ML-FSDR')
o.methods = {'BR','KernelBR'};
o.selector = @(A,B) FSDR_select(A,B','reader_stable');
o.featureCount = 50;
[mu,se,V,info] = mlc_run('enron',o);
~~~

The callback must return a permutation of all original feature indices. Only outer training rows reach the callback. Selection precedes the estimators' internal tuning. See `info.columns` and `info.selectionSeconds` for selected features and the separate cost of ranking and slicing. The paper adapters keep native decisions and use model-specific ranking outputs such as PACC marginals. Use a trusted local checkout.

The smaller panel below averages CAL500, Emotions, Enron, Flags, Image, Scene and Yeast on the same 31 splits. These results compare toolbox configurations on common data. Each paper has its own experimental protocol.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|
| BR | 0.20358 | 0.82331 | 0.43779 | 0.56364 |
| KernelBR | 0.27008 | 0.83135 | 0.52624 | 0.66412 |
| rCC | 0.20358 | 0.82331 | 0.43779 | 0.56364 |
| ECC | 0.20358 | 0.82331 | 0.43779 | 0.56364 |
| MLKNN | 0.18919 | 0.81733 | 0.34190 | 0.49183 |
| OPLS+BR | 0.20488 | 0.83086 | 0.43296 | 0.57124 |
| PCA+BR | 0.20441 | 0.83134 | 0.42325 | 0.57796 |
| CLMLC | 0.23700 | 0.82165 | 0.42376 | 0.56351 |
| PACC | 0.24362 | 0.82344 | 0.45853 | 0.59033 |
| PACCLDF | 0.28532 | 0.82698 | 0.50356 | 0.64305 |
| MLSF | 0.29790 | 0.83927 | 0.49509 | 0.63213 |
| CLMLC_V13 | 0.30405 | 0.83694 | 0.49656 | 0.63553 |
| oCC | 0.31065 | 0.84213 | 0.49316 | 0.64075 |
| EoCC | 0.30809 | 0.84622 | 0.50001 | 0.65207 |

## Reproduce

~~~matlab
addpath('tests')
test_toolbox()
% Check the archived results, or repeat a four-method comparison
summary = summarize_auto();
% methods = {'F1GCV','SetGCV','GuardGCV','AutoGCV'};
% benchmark_adaptive('comparison8.csv',[],8,methods)
% fresh = summarize_auto('comparison8.csv');
% benchmark_adaptive('auto1.csv',[],1,'AutoGCV')
% benchmark_adaptive('auto7.csv',[],7,'AutoGCV')
% benchmark_guard_time('auto-time.csv',[],true)
benchmark_calibration('comparison.csv',{'flags','image'})
% Omit the dataset list to run the first trial on all 31 datasets
benchmark_gcv('gcv-trial1.csv',{'flags','image'},1)
% Run the full second trial on a fresh output path
% benchmark_gcv('gcv-trial2.csv',[],2)
% Reproduce joint_results.csv in three parts, then time the four presets
% benchmark_joint('joint1.csv',[],1,{'JointBR','JointGCV'})
% benchmark_joint('joint2.csv',[],2,{'JointBR','JointGCV'})
% benchmark_joint('joint3.csv',[],3,{'BalancedBR','GCVBR','Context','Tuned','JointBR','JointGCV'})
% benchmark_joint_time('times.csv')
% Compare JointGCV and AdaptiveGCV on the first and fourth partitions
% benchmark_adaptive('adaptive1.csv',[],1)
% benchmark_adaptive('adaptive4.csv',[],4)
% benchmark_adaptive_time('adaptive-times.csv','/absolute/path/to/6160495')
% F1GCV and the two reference presets on the same partitions
% benchmark_adaptive('f1-trial1.csv',[],1,'F1GCV')
% benchmark_adaptive('f1-trial4.csv',[],4,'F1GCV')
% benchmark_adaptive('f1-trial5.csv',[],5,{'JointGCV','AdaptiveGCV','F1GCV'})
% benchmark_adaptive_time('f1-time.csv','/absolute/path/to/8d16941',[],'F1GCV')
% SetGCV with 961acd6 as the trial 6 reference
% benchmark_adaptive('set1.csv',[],1,'SetGCV')
% benchmark_adaptive('set5.csv',[],5,'SetGCV')
% benchmark_adaptive('set6.csv',[],6,'SetGCV')
% benchmark_adaptive('reference6.csv',[],6,'F1GCV')  % Run at 961acd6
% benchmark_calibration_time('cal.csv','/absolute/path/to/961acd6')
% benchmark_adaptive_time('set-time.csv','/absolute/path/to/961acd6',[],'SetGCV')
% GuardGCV with d8b85cc as the trial 7 reference
% benchmark_adaptive('guard1.csv',[],1,'GuardGCV')
% benchmark_adaptive('guard6.csv',[],6,'GuardGCV')
% benchmark_adaptive('guard7.csv',[],7,'GuardGCV')
% benchmark_adaptive('reference7.csv',[],7,{'F1GCV','SetGCV'})  % Run at d8b85cc
% benchmark_guard_time('guard-time.csv')
% Compare against a local checkout of 5b93350
% benchmark_br_pair('fit.csv','/absolute/path/to/old',{'flags','scene'},'eval.csv')
% benchmark_kernel_pair('scene','/absolute/path/to/previous/MLC_toolbox')
benchmark_toolbox('enron',{'BR','KernelBR'},tempname,'full')
% Optional with the two companion repositories checked out
test_companions('../MLC_Matlab','../ML-FSDR')
~~~

The [workflow](.github/workflows/verify.yml) runs the native regression suite and Enron example under MATLAB and Octave. The full benchmark was run separately in Octave. Software versions can change generated permutations or numerical ties. Use the same saved folds for exact comparisons.

## Other methods and credits

The original method folders remain available via `addAllpath`. These include HOMER, RAkEL, COCOA, label-space reductions, feature selection, neural methods, label powerset and SVM wrappers. See the original [method catalog](https://github.com/futuresun912/MLC_toolbox/blob/b8f081678669539c90b90ac78e957cb7c7306eec/README.md) and [dependency notes](README). These optional legacy paths were outside the benchmark. Some require compatible third-party tools or compiled bindings. Review each dependency before running its setup. The legacy Comparison script uses LIBLINEAR and graphics.

Contributors include Keigo Kimura (KKimura360) and Lu Sun (futuresun912). See [LICENSE](LICENSE) for the toolbox license and the upstream directories for third-party credits.

## Citation

If you use MLC Toolbox in your research, please cite the toolbox paper.

Keigo Kimura, Lu Sun and Mineichi Kudo. [MLC Toolbox: A MATLAB/OCTAVE Library for Multi-Label Classification](https://arxiv.org/abs/1704.02592). *CoRR*, abs/1704.02592, 2017.

~~~bibtex
@article{kimura2017mlctoolbox,
  author        = {Kimura, Keigo and Sun, Lu and Kudo, Mineichi},
  title         = {{MLC Toolbox}: A {MATLAB/OCTAVE} Library for Multi-Label Classification},
  journal       = {CoRR},
  volume        = {abs/1704.02592},
  year          = {2017},
  eprint        = {1704.02592},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/1704.02592}
}
~~~

### Method references

For work that uses one of the following methods, please also cite its original paper.

~~~bibtex
@inproceedings{SunKudo2015PACC,
  author    = {Lu Sun and Mineichi Kudo},
  title     = {Polytree-Augmented Classifier Chains for Multi-Label Classification},
  booktitle = {Proceedings of the Twenty-Fourth International Joint Conference on Artificial Intelligence},
  series    = {IJCAI 2015},
  pages     = {3834--3840},
  year      = {2015},
  address   = {Buenos Aires, Argentina},
  url       = {https://ijcai.org/proceedings/2015/539}
}

@article{sun2019paccldf,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Multi-label classification by polytree-augmented classifier chains with label-dependent features},
  journal = {Pattern Analysis and Applications},
  year    = {2019},
  volume  = {22},
  number  = {3},
  pages   = {1029--1049},
  doi     = {10.1007/s10044-018-0711-6},
  url     = {https://doi.org/10.1007/s10044-018-0711-6}
}

@inproceedings{sun2016mlsf,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {Multi-Label Classification with Meta-Label-Specific Features},
  booktitle = {2016 23rd International Conference on Pattern Recognition ({ICPR})},
  year      = {2016},
  pages     = {1612--1617},
  publisher = {IEEE},
  address   = {Cancun, Mexico},
  doi       = {10.1109/ICPR.2016.7899867},
  url       = {https://doi.org/10.1109/ICPR.2016.7899867}
}

@inproceedings{sun2016clmlc,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {A Scalable Clustering-Based Local Multi-Label Classification Method},
  booktitle = {Proceedings of the 22nd European Conference on Artificial Intelligence ({ECAI} 2016)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {285},
  publisher = {IOS Press},
  year      = {2016},
  pages     = {261--268},
  doi       = {10.3233/978-1-61499-672-9-261},
  url       = {https://doi.org/10.3233/978-1-61499-672-9-261}
}

@article{sun2018occ,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Optimization of classifier chains via conditional likelihood maximization},
  journal = {Pattern Recognition},
  volume  = {74},
  pages   = {503--517},
  year    = {2018},
  doi     = {10.1016/j.patcog.2017.09.034},
  url     = {https://doi.org/10.1016/j.patcog.2017.09.034}
}
~~~
