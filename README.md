# MLC_toolbox

Build multi-label classifiers from ordered MATLAB or GNU Octave stages. [Sample.m](Sample.m) compares BR, KernelBR and BalancedBR on all five stored Enron folds. The default benchmark requires only this checkout. It does not call FastXML, LIBSVM, LIBLINEAR or a MEX file.

## Start here

Run from the repository root.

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
- For custom data, pass `struct('data',X,'target',Y','indices',ids)` as the first argument, where Y is N × L with 0/1 or −1/+1 labels. Supply one column of consecutive fold IDs per trial or a single 0/1 train/test indicator.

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

## What changed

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
benchmark_calibration('comparison.csv',{'flags','image'})
% Omit the dataset list to run all 31 datasets
% benchmark_kernel_pair('scene','/absolute/path/to/previous/MLC_toolbox')
benchmark_toolbox('enron',{'BR','KernelBR'},tempname,'full')
% Optional with the two companion repositories checked out
test_companions('../MLC_Matlab','../ML-FSDR')
~~~

The [workflow](.github/workflows/verify.yml) runs the native regression suite and Enron example under MATLAB and Octave. The full benchmark was run separately in Octave. Software versions can change generated permutations or numerical ties. Use the same saved folds for exact comparisons.

## Other methods and credits

The original method folders remain available via `addAllpath`. These include HOMER, RAkEL, COCOA, label-space reductions, feature selection, neural methods, label powerset and SVM wrappers. See the original [method catalog](https://github.com/futuresun912/MLC_toolbox/blob/b8f081678669539c90b90ac78e957cb7c7306eec/README.md) and [dependency notes](README). These optional legacy paths were outside the benchmark. Some require compatible third-party tools or compiled bindings. Review each dependency before running its setup. The legacy Comparison script uses LIBLINEAR and graphics.

Contributors include Keigo Kimura (KKimura360) and Lu Sun (futuresun912). See [LICENSE](LICENSE) for the toolbox license and the upstream directories for third-party credits.

## Citing these methods

Please cite the corresponding papers when using a method.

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
