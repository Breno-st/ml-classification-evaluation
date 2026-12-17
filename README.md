# ml-classification-evaluation

Notebook for a classification competition in the **LINGI2262** machine-learning course
(UCLouvain). `Competition.ipynb` covers:

- feature selection on a very wide table (over a million scalar columns plus categorical views);
- bagged decision trees and nested cross-validation for hyper-parameter choice and model comparison;
- balanced classification rate (BCR) as the evaluation metric, with training/validation distributions plotted.

The learning algorithms (`bootstrapped_aggregation`) and the cross-validation tools come from my
own package [ds_utils](https://github.com/Breno-st/ds_utils).

## Data

`train1.rar`, `train2.rar` and `test.rar` hold the competition data (Git LFS). `comp.csv` is a
small result file. Intermediate files are not kept; they are rebuilt by the notebook.

## Status

Course project, not maintained. The notebook still contains some hard-coded local paths and a
list of next development steps.
