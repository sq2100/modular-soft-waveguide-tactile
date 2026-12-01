# Modular Soft Optical Waveguides for Three-Axis Force and Distributed Contact Sensing

Jingyi Zhou, Qi Shao, Si-Xiao Yu, Yixin Wang, Xin-Jun Liu, and Huichan Zhao

## Quick Start (Inverse KNN Evaluation)

```bash
python -m pip install -r requirements.txt
python triaxial_modeling/eval_inverse_knn.py
```

Reproduces the three-axis inverse-KNN force estimates and bootstrap confidence intervals on the 30 held-out test loads (`RMSE = 0.197, 0.171, 0.120 N` for `Fx, Fy, Fz`) directly from the exported forward-GPR grid without requiring MATLAB.

## Repository Contents

| Path | Contents |
| --- | --- |
| `triaxial_modeling/data/` | `calibration_729pts.csv` (729 measured loads with split flags), `forward_gpr_grid_9261pts.csv` (9,261 predicted grid points), and `heldout_test_30pts.csv` (30 held-out test loads). |
| `triaxial_modeling/matlab/` | Saved MATLAB forward-GPR models (`PL1`–`PL3`; inputs `Fx, Fy, Fz` in N, outputs in dB). |
| `characterization/` | Tangential simulation (`fig3d`), uniaxial response (`fig4e`), 3-module repeatability (`75` contact windows, baselines/slopes, within/between-device summaries), 3-cycle drift, and 1,000-cycle stability tables. |
| `demos/joystick/` | 2,281 labeled training frames, saved KNN model (`V1–V3, PL1–PL3`), and two test runs (optical + reference F/T). |
| `demos/gripper/` | Offline shear regression (`1,921` train / `480` test), online regression (`702` frames), offline classification (`2,401` frames), and online classification (`1,501` frames). |
| `demos/ur3_network/` | Four-node UR-3 recording (`1,201` frames at 10 Hz via Arduino Mega 2560 I²C polling; groups `G, V, A, C`, 3 channels each in dB; host threshold detection). |
| `hardware/pcb/` | Hexagonal node PCB (EasyEDA Pro) and flexible sensor-lead FPC layouts (Altium). |

## License

Code is released under the MIT License; datasets and PCB/FPC designs are released under CC BY 4.0 (see `LICENSE`).
