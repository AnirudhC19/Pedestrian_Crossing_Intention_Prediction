# === Run all benchmark and ablation models on JAAD dataset (PowerShell) ===
$python = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

Write-Host "Running benchmark comparison..." -ForegroundColor Cyan
& $python train_test.py -c config_files/baseline/PCPA_jaad.yaml
& $python train_test.py -c config_files/baseline/SingleRNN.yaml
& $python train_test.py -c config_files/baseline/SFRNN.yaml
& $python train_test.py -c config_files/ours/MASK_PCPA_jaad_2d.yaml

Write-Host "Running ablation study models..." -ForegroundColor Cyan
& $python train_test.py -c config_files/laterfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files/earlyfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files/hierfusion/MASK_PCPA_jaad.yaml
& $python train_test.py -c config_files/baseline/PCPA_jaad_2d.yaml
& $python train_test.py -c config_files/laterfusion/MASK_PCPA_jaad_2d.yaml
& $python train_test.py -c config_files/earlyfusion/MASK_PCPA_jaad_2d.yaml
& $python train_test.py -c config_files/hierfusion/MASK_PCPA_jaad_2d.yaml
