# NeuroBridge 4 s offline demo

## Run or rebuild the portable demo

Open `demo/index.html` directly in a modern browser. GitHub's file viewer shows the source; download or clone the repo to run the HTML. The page labels its deterministic fixtures as synthetic and does not display any measured validation results inside the synthetic view.

From the repo root, with Python 3.11+ and no third-party packages:

```text
python demo/build.py
python demo/build.py check
python -m unittest discover -s demo -p "test_*.py" -v
```

The browser runs only local HTML, CSS and JavaScript. At the end of the simulated four-second wait, the page highlights one side or abstains. The slider changes the minimum of the larger of the two predicted probabilities. Coverage is commands divided by all trials; error among commands is wrong commands divided by emitted commands (undefined when none are emitted). The 0.50 baseline always emits a command.

## Real validation, separate from the portable demo

Source: [WBCIC-SHU motor imagery EEG dataset](https://doi.org/10.1038/s41597-025-04826-y), published two-class MAT derivatives, 58 channels × 1,000 samples at 250 Hz. The checkpoint was frozen. This run applied the saved training-fitted channel z-score, used only the original eight validation participants, and did not retrain the decoder or use test participants.

| Evaluation | Confidence only | Confidence + signal descriptors |
| --- | ---: | ---: |
| 50% coverage, retrospective matched quota | 9.08% error | 9.17% error |
| 67% coverage, retrospective matched quota | 11.79% error | 12.13% error |
| 80% coverage, retrospective matched quota | 14.30% error | 14.35% error |
| 67% target, thresholds selected without the evaluated participant | 66.3% coverage; 8.5% error | 65.2% coverage; 9.2% error |

All errors in the table are pooled among emitted commands. Matched quotas are set separately within each evaluated participant using scores from their complete set of trials. This is a retrospective ranking comparison, not a threshold that can be used online. The last row uses thresholds chosen on other validation participants; the learned gate used a regularized logistic model on confidence and four signal descriptors. This is exploratory validation, not a recommendation to ship a threshold or a claim that all learned gates are worse.

With a single fixed threshold of 0.75, confidence-only emitted on 66.3% of trials and had 8.8% error among commands (0.4–32.0% across participants). This fixed-threshold result is separate from the 67% target comparison. The archived NPY validation run gave 71.63% balanced accuracy; input arrays and label order differ from the MAT run, so 80.79% on MAT is not evidence that the model improved.

## Rebuild the real validation replay privately

If you already have the audited validation and policy-comparison JSON reports, keep both outside the Git checkout and run:

```text
python demo/build.py private "PATH/eegnet_4s_validation.json" "PATH/eegnet_4s_policy_comparison.json" "PATH/NeuroBridge_4s_Demo_Validation.html"
```

Use a new output filename; the command won't overwrite an existing replay. The builder checks matching artifact fingerprints, cohort IDs and comparison counts. It renders from saved predictions and does not rerun inference or fit the policies. Recomputing the original analysis requires the matching checkpoint, training-fitted preprocessor, split and original derivative inputs. The private HTML embeds trial IDs, labels, and model probabilities even though it doesn't embed EEG. Keep it, the input reports, checkpoints, and signed-in or local artifacts out of any public release. The repo's only runnable bundle is synthetic; the measured findings here are aggregates.
