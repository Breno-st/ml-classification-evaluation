# ml-classification-evaluation

Notebook for a classification competition in the **LINGI2262** machine-learning course
(UCLouvain). `Competition.ipynb` covers:

- feature selection on a very wide table (over a million scalar columns plus categorical views);
- bagged decision trees and nested cross-validation for hyper-parameter choice and model comparison;
- balanced classification rate (BCR) as the evaluation metric, with training/validation distributions plotted.

The learning algorithms (`bootstrapped_aggregation`) and the cross-validation tools come from my
own package [ds_utils](https://github.com/Breno-st/ds_utils).

## Why I did it

The number of samples was not enough to train a neural model, so I chose methods that work
with little data. Bagged decision trees act as a voting system, and combined with nested
cross-validation for fine-tuning they gave me a sound basis for both evaluating and tuning the
models: the inner loop picks the hyper-parameters and the outer loop estimates how well that choice
generalises.

The next step I planned was a larger voting system that combines SVM, trees and a perceptron.

## Data

The competition data (`train1`, `train2` and `test`, about 470 MB compressed) is not stored in this
repository. It is meant to be hosted separately and the link added here. `comp.csv` is a small
result file. Intermediate files are not kept; the notebook rebuilds them.

## Status

Course project, not maintained. The notebook still contains some hard-coded local paths and a
list of next development steps.
