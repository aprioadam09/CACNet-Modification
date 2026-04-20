# GhostNet Laptop Demo Template

Isi folder ini ke dalam root project:
- `demo_live_ghostnet_onnx.py` -> simpan sebagai `demo_live/demo_live_ghostnet_onnx.py`
- `requirements_demo.txt` -> simpan sebagai `demo_live/requirements_demo.txt`
- `.vscode/settings.json`
- `.vscode/launch.json`

Jalankan dari root project:
```powershell
python demo_live/demo_live_ghostnet_onnx.py --model ptq/onnx/ghostnet/ghostnet_best-FCDB_iou_full.onnx
```
