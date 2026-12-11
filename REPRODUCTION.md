# Reproduction Instructions

## Environment

The recorded run used Python 3.11.15, PyTorch 2.5.1+cu121, NumPy 2.3.5,
Transformers 4.57.6, timm 1.0.27, einops 0.8.2, h5py 3.16.0, Open3D 0.19.0,
SciPy 1.17.1, and scikit-learn 1.8.0 on Linux x86_64. Six CUDA devices were
used for the formal refinement. No GPU command is executed by this archive.

Set portable roots rather than editing source files:

```bash
export WORDPART_ROOT=/path/to/wordpart3d
export COSMO3D_ROOT=/path/to/compatible_public_dependency_tree
export WORDPART_TRAIN_DATA_ROOT=/path/to/train_data_v5_5_spatial_nomask
```

The dependency tree must provide the imported public backbone, decoder,
augmentation, loss, collate, and evaluation interfaces. Text models must
already be installed locally; submitted scripts do not download them.

## Refinement command

The exact paper recipe is represented by:

```bash
python -m training.train_refinement_v649 \
  --ckpt_dir OUTPUT_DIR \
  --init_model_path /path/to/v6_2_epoch_150.pth \
  --train_data_root /path/to/train_data_v5_5_spatial_nomask \
  --fusion_mode residual_color_desc_spatial_notype \
  --n_epoch 3 --save_every 1 --extra_save_epochs 1,2,3 \
  --batch_size 16 --accum_steps 3 --num_workers 4 \
  --lr 5e-5 --eta_min 5e-6 \
  --lambda_h 1.0 --lambda_ca 0.2 --lambda_cb 5.0 --drop_ca_last_n 30 \
  --semantic_anchor_slot_prob 0.10 \
  --semantic_desc_only_prob 0.20 \
  --semantic_partial_dropout_prob 0.30 \
  --semantic_keep_fixed_part 1 \
  --lambda_part_query 0.0 \
  --lambda_part_desc_query 0.10 --part_desc_query_detach_backbone 1 \
  --lambda_desc_query 0.05 --desc_query_detach_backbone 1 \
  --lambda_spatial_query 0.06 --lambda_part_spatial_query 0.06 \
  --spatial_query_detach_backbone 1 --spatial_aux_present_only 0 \
  --lambda_olddot_mask 0.20 --olddot_mask_warmup_epochs 2.0 \
  --olddot_mask_include_part_query 1 \
  --temp_min 1.0 --temp_max 100.0 \
  --freeze_fusion_grad_epochs 1.0 --seed 123
```

The actual run used DDP on six GPUs, batch 16 per process, and accumulation 3.
The paper reports one frozen training trajectory, not a multi-seed training CI.

## Evaluation

`evaluation/eval_standard_16.py --help` exposes each benchmark, pose, and
prompt switch. Use `--checkpoint_path PATH`; no default checkpoint is embedded.
The formal run used batch size 1. PartNet-E results require category-level
aggregation; the other reported settings use sample-average mIoU.

`evaluation/eval_open_description.py` takes separate `--aligned_root` and
`--parsed_root` paths so aligned diagnostics and parser-chain deployment inputs
cannot be silently mixed. The complete natural-language description remains D.

## Offline evidence

The five scripts in `../offline_analysis/` can be run directly against saved result rows.
They require no model, GPU, network service, or checkpoint. The description and
Human-30 evidence under `../../data_supplement/` is directly inspectable.
