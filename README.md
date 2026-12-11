# WordPart3D

Official code for **WordPart3D: Open-Ended Language Guidance for 3D Part Segmentation** (AAAI-27).

Chunyang Wang, Wei Wang, Yinlin Hu, and Yunchao Wei.

WordPart3D segments a target part of a 3D point cloud from an open-ended description. The model uses part, color, spatial, and complete-description factors.

- [Supplementary material](supplementary/wordpart_supplementary.pdf)
- [Installation and reproduction](REPRODUCTION.md)
- [Paper-to-code map](PAPER_CODE_MAP.md)
- [Expected results](EXPECTED_RESULTS.md)
- Upstream geometry: [3DCoMPaT200](https://github.com/3DCoMPaT200/3DCoMPaT200)

## Quick check

Set up the Python environment described in [REPRODUCTION.md](REPRODUCTION.md). From the repository root:

~~~sh
python -m tests.test_fusion_contract
~~~

The CPU smoke test exercises the four-factor fusion module. Full segmentation requires CUDA, the upstream dependency tree, benchmark assets, and the frozen checkpoint. The open-description evaluator accepts prepared aligned and parser-derived inputs. The scripts here cover cached parser outputs.

## Evaluation and training

Use the [reproduction instructions](REPRODUCTION.md) for checkpoint, feature-root and benchmark setup, 16-setting evaluation, and refinement. The final paper checkpoint is WordPart v6.49 epoch 3. Its SHA-256 is recorded in the [checkpoint manifest](config/checkpoint_manifest.json).

- [Description annotations](https://huggingface.co/datasets/Fly-Eyes/WordPart3D)
- [Paper checkpoint (v6.49, epoch 3)](https://huggingface.co/Fly-Eyes/WordPart3D)

## License

The original WordPart3D software and its code documentation are released under the [MIT License](LICENSE). Third-party dependencies retain their upstream licenses. The paper and supplementary PDF, datasets, and model weights are outside the scope of this software license.

## Citation

~~~bibtex
@inproceedings{wang2027wordpart3d,
  title = {{WordPart3D}: Open-Ended Language Guidance for {3D} Part Segmentation},
  author = {Wang, Chunyang and Wang, Wei and Hu, Yinlin and Wei, Yunchao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
~~~
