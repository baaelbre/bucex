# BUCEX 1.0.1

Released for the seasonal Uccle experiments, 24 December 2026.

- Dynamic local linear trends now use a joint update of the initial level, initial slope and grouped innovations after every usual sweep. The shared scales remain free. The model, observation likelihoods and priors are unchanged.
- Each seasonal fit exports early and final rate diagnostics, plus innovation-scale diagnostics. The MCMC record identifies the update, and chain combination checks it.
- Date fingerprints use a consistent calendar resolution. Saving a large archive streams the compressed payload through a temporary file. Loading verifies both the checksum and the model/data fingerprint.
- The private project includes 539 complete seasons through SON 2026. A shell launcher runs the paper suite and rebuilds the manuscript figures in a fresh project.
- Model summaries process one time slice at a time. Sensitivity comparisons load one archive at a time.
