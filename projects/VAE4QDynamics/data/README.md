The datasets are not stored on GitHub. Download them from Hugging Face, [`PaulinDS/VAE4QDynamics`](https://huggingface.co/datasets/PaulinDS/VAE4QDynamics), from `projects/VAE4QDynamics/` (`pip install huggingface_hub`):

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="PaulinDS/VAE4QDynamics", repo_type="dataset", allow_patterns="*.npz", local_dir="data")
```

or regenerate them, also from `projects/VAE4QDynamics/` (the regenerated snapshots are bit-for-bit identical to those of the paper; see the main README for the content and size of the files):

```bash
python data_generation/TFIM_dataset.py --preset train   # data/tfim_snapshots_1d.npz            (~10 s)
python data_generation/TFIM_dataset.py --preset test    # data/tfim_snapshots_1d_other_gs.npz   (~2 min, needs JAX)
python data_generation/drivenPXP_dataset.py             # data/pxp_driven_dataset.npz           (a few hours on one core, 0.54 GB)
```
