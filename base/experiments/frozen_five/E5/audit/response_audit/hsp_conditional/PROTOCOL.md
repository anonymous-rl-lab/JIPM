# Hsp12 conditional decoding protocol

Locked before fitting the conditional model or scoring either target. This is a historical development panel.

## Question and observations

For each of the original 144 gene pairs having both signed readout labels, predict the duration-parent label when only the rate-parent label is revealed. Repeat as a separate experiment with duration revealed and rate targeted. A positive/negative label uses the original canonical A/B coding. Revealing one sign assumes that sign has already been measured or independently assigned for the test pair. The training unit and scoring denominator are the unordered gene pair.

The only pair-specific addition to the blind input is the single revealed sign. No target label, true switch indicator, measured double-perturbation trajectories, endpoint magnitudes, derived target proxies, or product/quotient that reconstructs the target enters prediction. The static input allowed in the archived 99 model comprises the original KCl static single/double phenotype and the two single-perturbation expression fingerprints transformed as in that model. These measurements define the permitted historical decoding scenario. No newly observed dynamics enter.

## Splits and fixed fits

For each test pair, omit every training row sharing either gene. Use the archived blinded additive ridge-0.3 base margins for the two endpoints. Within this outer fold the training pairs' margins are out of sample from fits omitting their two genes in addition to the test pair's two genes. Audit the complete eligible training relationship set for each fold and the underlying 464 single-endpoint training row identities/counts for every four-gene removal. Endpoint labels of disjoint training pairs may supervise the conditional learner; masked test targets are opened only during scoring.

For each target direction independently fit one regularized logistic model for agreement between the unknown target sign and the known sign. Four covariates, all invariant under A/B reversal, are the known sign times (1) the blind raw margin of the target endpoint, (2) the target minus known-endpoint raw margins, (3) the signed static proximity contrast (|D-SA|−|D-SB|)/(|D-SA|+|D-SB|), taking zero at a zero denominator, and (4) the antisymmetric expression coordinate of the archived fingerprint. Use inner-training mean and population standard deviation for scaling, an unpenalized intercept, and fixed mean logistic loss plus 0.1 times half the squared slope norm. Equal pair weights, no hyperparameter search, threshold 0.5, and an exact tie copies the revealed endpoint. Reversing A/B must preserve all agreement probabilities and reverse every predicted target sign.

## Evaluation

Use two prescribed references: copy the revealed endpoint, and the corresponding single predicted endpoint from the frozen blind 99/144 paired rule. For each direction report target correctness, separately on 42 genuinely switching and 102 stable pairs; gains and losses, named pair IDs, signed predictions and probabilities. The held other endpoint is given as correct by design. Report both conditional directions together descriptively, but do not count them as independent replicates or as a blind two-endpoint prediction. Do not select a direction, new feature, regularization strength, or positive subset on these outcomes.
