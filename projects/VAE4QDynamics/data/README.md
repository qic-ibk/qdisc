Due to the storage limit of github, we only provide the code regenerating the data:

```bash
python data_generation/TFIM_dataset.py --preset train   # data/tfim_snapshots_1d.npz
python data_generation/TFIM_dataset.py --preset test    # data/tfim_snapshots_1d_other_gs.npz
python data_generation/drivenPXP_dataset.py             # data/pxp_driven_dataset.npz
```
