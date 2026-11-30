# DSSAT empirical reward laws

`dssat.npz` represents seven empirical crop-yield laws, each originally containing
one million observations. Sorted unique yields and integer multiplicities preserve
the exact distribution without subsampling, smoothing or unsafe deserialization.
All values are in kg/ha. `dssat.json` records means, extrema and SHA-256 checksums
for both the source sample and this numeric representation.

The data accompany the [Fast Nonparametric paper](../../docs/references.md#fast2023)
and were recovered from its official supplementary experiment materials. The
Dirichlet suite uses raw yields; the Fast suite uses the supplement's common-maximum
normalization. This file is research experiment data, separate from the library's
Python implementation. It is not the exact CVaR-paper DSSAT sample, whose reported
means differ. That application's experiments are marked blocked.
