# === Run all benchmark and ablation models on PIE dataset (PowerShell) ===
$python = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

Write-Host "Running benchmark comparison on PIE..." -ForegroundColor Cyan
& $python train_test.py -c config_files_pie/baseline/PCPA_jaad.yaml
& $python train_test.py -c config_files_pie/baseline/SingleRNN.yaml
& $python train_test.py -c config_files_pie/baseline/SFRNN.yaml
& $python train_test.py -c config_files_pie/ours/MASK_PCPA_jaad_2d.yaml

Write-Host "Running ablation study models on PIE..." -ForegroundColor Cyan
& $python train_test.py -c config_files_pie/laterfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files_pie/earlyfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files_pie/hierfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files_pie/baseline/PCPA_jaad_2d.yaml
& $python train_test.py -c config_files_pie/laterfusion/MASK_PCPA_jaad_2d.yaml
& $python train_test.py -c config_files_pie/earlyfusion/MASK_PCPA_jaad_2d.yaml
& $python train_test.py -c config_files_pie/hierfusion/MASK_PCPA_jaad_2d.yaml
