# Expected Results and Run Counts

The frozen paper checkpoint is WordPart v6.49 epoch_3. It is one training run
initialized from one v6.2 epoch_150 checkpoint. Reported standard and
open-description values are deterministic evaluations of that frozen model;
object-bootstrap intervals resample saved evaluation objects and do not
represent repeated training runs.

Key expected endpoints include:

- all 16 standard benchmark settings use the same epoch_3 checkpoint;
- 3DCompat-Coarse parser-chain open-description evaluation: approximately
  83.15% sample-average mIoU under the paper table protocol;
- aligned full-factor diagnostic: 85.94% sample-average mIoU;
- aligned description-only diagnostic: 81.61% sample-average mIoU;
- the semantic-coverage component metric is the unweighted mean over the 15
  non-empty P/C/S/D combinations.

Exact table rows, eligibility counts, bootstrap seeds, and cached Human-30
records are provided by the existing analysis/data supplement. Small numerical
differences can result if benchmark batch size, point upsampling, prompt format,
pose, or aggregation protocol is changed.

The checkpoint is not bundled, so these endpoints cannot be regenerated from
this archive alone. The manifest records the exact weight hashes for future
release and external verification.
