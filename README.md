# YOLO11 Dual-Modal 3-Innovation Repository

This repository is a standalone project version for the dual-modal YOLO11 line built around these three points:

1. `GhostNetV2` backbone
2. `concat_fusion`
3. `UIOU` loss

It is prepared for GitHub upload without training results, datasets, logs, or temporary files.

## Base

- Base version: `Ultralytics 8.3.0`
- This directory has been reorganized into an independent repository-style project.

## Included

- Training entry
- Dual-modal dataset loader integration
- Dual-modal YOLO model registration
- GhostNetV2 + concat fusion model YAML
- UIOU / EIOU / MPDIOU related loss switches
- Multimodal data template
- Full `ultralytics` source tree required by this project
- Dependency file

## Not Included

- `runs*`
- `datasets*`
- `original dataset`
- reviewer reports and outputs
- local checkpoints such as `best.pt`, `last.pt`
- local cache artifacts

## Important Note

`ultralytics/nn/tasks.py` looks for an optional file:

- `ultralytics/lcnet/ghostnetv2.bin`

That file is not included here because it is not present in the current workspace. If absent, training falls back to random initialization for GhostNetV2.

## Main Model File

- `yaml/yolo11-dual-ghv2-concat.yaml`

This is the model architecture file corresponding to:

- `GhostNetV2 + concat_fusion`

The third innovation point `UIOU` is enabled at training time through CLI flags, for example:

```bash
python 2_train.py --weights yaml/yolo11-dual-ghv2-concat.yaml --data data_multimodal_template.yaml --batch 32 --uiou True
```

## Repository Layout

- `2_train.py`: training entry
- `yaml/yolo11-dual-ghv2-concat.yaml`: main 3-innovation model file
- `data_multimodal_template.yaml`: multimodal dataset template
- `ultralytics/`: source tree used by this repository

## How To Use

1. Create a clean environment.
2. Install dependencies from `requirements.txt`.
3. Prepare your own multimodal dataset yaml based on `data_multimodal_template.yaml`.
4. Train the model.

Example:

```bash
python 2_train.py --weights yaml/yolo11-dual-ghv2-concat.yaml --data data_multimodal_template.yaml --batch 32 --uiou True
```

## Scope

This repository is meant to publish the model code for the confirmed 3-innovation line, not the local reviewer rerun workspace.

## License Reminder

Parts of this package derive from Ultralytics code. Keep the corresponding upstream license obligations when publishing.
