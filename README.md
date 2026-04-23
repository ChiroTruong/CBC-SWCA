# Official Code for Learning to Correct Cross-Modality Bounding Box Shifts in Drone-Based RGBT Object Detection
The directory mmdetection-cbcswa is the implementation for horizontal object detection (HBB). Experiments on the RGBTDronePerson dataset are conducted under the mmdetection framework.

The directory mmrotate-cbcswa is the implementation for oriented object detection (OBB). Experiments on the DroneVehicle dataset are conducted under the mmrotate framework.

## Presiquities 
Pytorch 1.12.1+cu116

mmcv-full 1.7.1

mmrotate 0.3.4

mmdetection 2.28.2


## HBB Version
### Data
[RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson/)

Organize RGBTDronePerson data into:
```
RGBTDronePerson
|-train
  |--annotation
  |--thermal
  |--visible
|-val
  |--annotation
  |--thermal
  |--visible
train_thermal.json
val_thermal.json
```
#### Additional Annotations for the Visible Modality
Additional visible annotations are in [Google Drive](https://drive.google.com/file/d/1aAlgSY8tWA4RDIi88l83mFtrdvj0KAGa/view?usp=drive_link).
Corresponding thermal annotations are in [Google Drive](https://drive.google.com/file/d/1Cxp6Hau20jRQowEAU7ST5wwI_kRUQq65/view?usp=drive_link).

### Models
[Google Drive](https://drive.google.com/drive/folders/1WJgpEMfFbgYIXVYAcHIOnvYBnS-30P69?usp=sharing)

### Train
```
cd mmdetection-cbcswa
# Baseline
python tools/train.py cbcswa_configs/atss_f_swins_fpn_qls_dp.py
# Our method
python tools/train.py cbcswa_configs/atss_swins_fpn_swalign_qls_mtbc_dp.py
```
### Training Log
See log files in the directory "work_dirs".

### Evaluate aSim Between Corrected GTs and Real GTs
Corrected GTs are saved to the "data" directory under the corresponding work directory every epoch. 
For example, the file containing corrected GTs for the epoch 24 model is named "new_data_23.pkl"

Real GTs are in "train_thermal.json".
Run "mmdetection-cbcswa/tools/analysis_tools/my_dist_evaluation.py".

### Visualize Corrected GTs and Uncorrected GTs
Run "mmdetection-cbcswa/tools/analysis_tools/vis_corrected_gt_boxes.py".

## OBB Version
### Data
[DroneVehicle](https://github.com/VisDrone/DroneVehicle)

Organize DroneVehicle data into:
```
DroneVehicle
|-train
  |--thermal_cropped
  |--thermal_label_dota
  |--visible_cropped
  |--visible_label_dota
|-test
  |--thermal_cropped
  |--thermal_label_dota
  |--visible_cropped
  |--visible_label_dota
|-val
  |--thermal_cropped
  |--thermal_label_dota
  |--visible_cropped
  |--visible_label_dota
```

#### Generate Shift Subset
Run "mmrotate-cbcswa/generate_dronevehicle_shift_subset/get_shift_subset.py".

### Models
[Google Drive](https://drive.google.com/drive/folders/1UF8rPcRXl0Nlb8axLumrBVlRThAt99iu?usp=drive_link)

### Train
```
cd mmrotate-cbcswa
# Baseline on DroneVehicle 
python tools/train.py cbcswa_configs/rotated_atss_f_obb_swins_fpn_qls_1x_dv_tref_le90.py
# Our method on DroneVehicle
python tools/train.py cbcswa_configs/rotated_atss_mtbcsw_obb_swins_fpn_qls_1x_dv_tref_le90.py
# Baseline on DroneVehicle shift subset
python tools/train.py cbcswa_configs/rotated_atss_f_obb_swins_fpn_qls_1x_dvshift_tref_le90.py
# Our method on DroneVehicle shift subset
python tools/train.py cbcswa_configs/rotated_atss_mtbcsw_obb_swins_fpn_qls_1x_dvshift_tref_le90.py
```

### Training Log
See log files in the directory "work_dirs".

### Evaluate aSim Between Corrected GTs and Real GTs
Corrected GTs are saved to the "data" directory under the corresponding work directory every epoch. 
For example, the file containing corrected GTs for the epoch 24 model is named "new_data_23.pkl"

Real GTs are in "visible_label_dota" (when the reference modality is thermal) or in "thermal_label_dota" (when the reference modality is visible).
Run "mmrotate-cbcswa/tools/analysis_tools/my_dist_evaluation.py".

### Visualize Corrected GTs and Uncorrected GTs
Run "mmrotate-cbcswa/tools/analysis_tools/vis_corrected_gt_boxes.py".
