# Wine dataset

This is the Wine dataset (178 observations, 13 measured chemical attributes,
three cultivars) distributed with scikit-learn. The original source is the
UCI Machine Learning Repository:

Aeberhard, S., & Forina, M. (1992). *Wine* [Dataset].
https://doi.org/10.24432/C5PC7J

Source: https://archive.ics.uci.edu/dataset/109/wine

Data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The MIT license in the repository applies to the implementation and not
to the original dataset.

The CSV preserves the bundled measurements, adds a zero-based row ID,
uses scikit-learn's zero-based cultivar labels, and normalizes column
names. Classification uses all 13 attributes; the supplementary regression
example predicts alcohol from the remaining 12 attributes. Cultivar and
row ID are never predictors. No additional dataset is included.
