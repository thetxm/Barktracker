# Sound model files for BarkTracker

`fmn04.onnx`, `fmn06.onnx` and `fmn10.onnx` are the "frame-wise MobileNets" of
[EfficientSED](https://github.com/theMoro/EfficientSED) (checkpoints `fmn*_strong.pt`), converted to ONNX with
`scripts/convert_fmn.py` from this repository. The weights are unchanged. MIT License, Copyright (c) 2024
Florian Schmid; see LICENSE.

`scripts/download_model.sh` fetches them from here and checks their SHA-256 sums. This branch shares no
history with the code and is not meant to be merged.
