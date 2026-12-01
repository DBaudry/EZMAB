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
Python implementation. The original CVaR-paper sample is stored separately in `dssat-cvar.npz`.

`dssat-cvar.npz` preserves the untransformed empirical sample used in the [CVaR paper](../../docs/references.md#cvar2021). Its checksums, seven planting dates, means, standard deviations and CVaRs are in `dssat-cvar.json`. All published rounded means and CVaRs match. The four-arm study uses the first four dates; the seven-arm study uses all dates. This dataset is also stored as unique integer yields and multiplicities, with no runtime pickle loading.
