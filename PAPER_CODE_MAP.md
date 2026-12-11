# Paper-to-Code Map

| Paper element | Submitted code | Audit note |
|---|---|---|
| P/C/S/D factor inputs | `training/dataset.py`, `model/network.py` | Six aligned slots are sampled jointly across factor tensors. Missing factors are zero tensors. |
| Factor encoders and gated fusion | `model/fusion.py` | Active mode is `residual_color_desc_spatial_notype`. P uses `part_adapter`; C uses `color_encoder` plus `attr_adapter`; S and D use their named adapters and gates. |
| No spatial type embedding or hard mask | `model/fusion.py` | The active `..._notype` branch skips `spatial_type_embed` and does not multiply by `spatial_has_mask`. Compatibility parameters remain in the checkpoint. |
| Point-query matching and mask output | `model/network.py`, `evaluation/eval_standard_16.py` | The wrapper returns point and fused-query features. Evaluation computes temperature-scaled dot products, background competition, nearest-point upsampling, and IoU. |
| Partial semantic robustness training | `training/dataset.py`, `training/train_refinement_v649.py` | Slot sampling, structured-factor dropout, partial-factor auxiliary queries, stop-gradient behavior, and dense mask supervision are exposed by CLI flags. |
| Three-epoch v6.49 refinement | `training/train_refinement_v649.py`, `config/v649_refinement.json` | Initialized from v6.2 epoch_150; fusion gradients are suppressed during epoch 1 and joint optimization follows in epochs 2-3 with one optimizer/scheduler state. |
| Standard 16 settings | `evaluation/eval_standard_16.py`, `evaluation/public_benchmark_adapter.py`, merge/collect scripts | Covers 3DCompat-Coarse/Fine, ShapeNet-Part, and PartNet-E under canonical/rotated and plain/decorated prompts. |
| Open descriptions and parser chain | `parser/`, `evaluation/eval_open_description.py` | Parser API execution is intentionally omitted. The submitted code consumes cached structured outputs and retains the complete description embedding. |
| Aligned factor diagnostics | `evaluation/eval_aligned_factor_modes.py`, `evaluation/merge_aligned_factor_modes.py`, `../offline_analysis/analyze_semantic_factor_ablation.py` | Aligned diagnostic inputs are kept separate from parser-chain deployment inputs. |
| Result aggregation and confidence intervals | `../offline_analysis/*.py`, evaluation merge/analyze scripts | Sample-average, PartNet category aggregation, key matching, and object-bootstrap analyses are recorded in the respective scripts. |

## Dependency boundary

`model/network.py` imports the public point backbone and target-region decoder
through their original module interfaces. Those third-party implementations
are not copied into this compact archive. `evaluation/public_benchmark_adapter.py`
is the project-side protocol adapter, not a complete third-party repository.

## Provenance limitation

There is no Git history for the experiment tree. The model and refinement
entrypoint files predate the frozen run and match the checkpoint structure.
The available `training/dataset.py` has a filesystem timestamp later on the
same day than the frozen run, and no byte-exact runtime copy was retained.
Its v6.49-observable behavior (28,159 valid objects; 0.10/0.20/0.30 sampling;
fixed slots 0/1; spatial fields and zeroing) is independently recorded in the
frozen training log, but byte-for-byte identity cannot be claimed.
