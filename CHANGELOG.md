# BUCEX 1.1.0

27 December 2026

- Added integrated_random_walk, structural_model, prior_change_sd and smoothed_pit to the public API.
- Aligned fitted normal Q–Q plots with the posterior average of the conditional CDF. The diagnostic normal_scores function still returns the mean of draw-wise normal scores.
- Set TX to red and TN to blue. Added four annotated prior grids.
- Set up a fresh study from the seasonal data with 25 combinations of slope and seasonal priors, five forecast origins and a pre-summer 2019 case. The local linear trend experiment is separate.
- Added local and Slurm entry points, resumable current-release fits and private-data exclusions.

# BUCEX 1.0.3

Private Uccle trend comparison, 26 December 2026.

- Add linear and smooth trend constructors. Include the smooth model in the joint slope update with the appropriate reduced design.
- Compare three matched trends, four smooth and nine local prior settings including their references, five validation windows and a one-step summer 2019 case. Decompose past warming and new trend variance by horizon.
- Add a resumable local runner, a Skiddo job array, matched forecast scores, 30-year risk projections and diagnostics. Keep the original suite under `skiddo.sh original`.
- Include independent tests for the second-difference penalty, Gaussian update, deterministic restrictions, forecast variance, attribution, scoring and recovery.

# BUCEX 1.0.2

Private seasonal experiment release, 26 December 2026.

- Apply the pilot's corrected Laplace reference to the GEV joint trend step throughout the seasonal suite. Preserve the direct Gaussian conditional and existing full-path samplers.
- Check sampler traces and record reference diagnostics. Compute the autocorrelation sequence for ESS across all lags at once.
- Show live jobs and chain progress. Collect convergence flags and sampler metrics across the 41 fit directories before rebuilding figures.
- Use the original six series for spring 1892 through autumn 2026. All profiles start separately from the pilot and previous releases.

# BUCEX 1.0.1

Released for the seasonal Uccle experiments, 24 December 2026.

- Dynamic local linear trends now use a joint update of the initial level, initial slope and grouped innovations after every usual sweep. The shared scales remain free. The model, observation likelihoods and priors are unchanged.
- Each seasonal fit exports early and final rate diagnostics, plus innovation-scale diagnostics. The MCMC record identifies the update, and chain combination checks it.
- Date fingerprints use a consistent calendar resolution. Saving a large archive streams the compressed payload through a temporary file. Loading verifies both the checksum and the model/data fingerprint.
- The private project includes 539 complete seasons through SON 2026. A shell launcher runs the paper suite and rebuilds the manuscript figures in a fresh project.
- Model summaries process one time slice at a time. Sensitivity comparisons load one archive at a time.
