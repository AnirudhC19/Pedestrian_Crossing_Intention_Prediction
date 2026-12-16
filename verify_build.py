"""
Verification and self-test script for Pedestrian Crossing Intention Prediction project.
Runs smoke tests on environment, dependencies, model architectures, and forward pass.
"""
import sys
import os
import yaml
import numpy as np

def run_tests():
    print("=" * 60)
    print(" Pedestrian Crossing Intention Prediction - Build Verification")
    print("=" * 60)

    # Step 1: Check dependencies
    print("\n[1/5] Checking dependencies...")
    import tensorflow as tf
    import cv2
    import sklearn
    import PIL
    import matplotlib
    import scipy
    import wget

    print(f"  [+] Python version:     {sys.version.split()[0]}")
    print(f"  [+] TensorFlow version: {tf.__version__}")
    print(f"  [+] NumPy version:      {np.__version__}")
    print(f"  [+] OpenCV version:     {cv2.__version__}")
    print(f"  [+] Scikit-Learn:       {sklearn.__version__}")
    print(f"  [+] SciPy:              {scipy.__version__}")
    print(f"  [+] Pillow:             {PIL.__version__}")
    print(f"  [+] PyYAML:             {yaml.__version__}")

    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  [+] GPU Device(s):      {[g.name for g in gpus]}")
    else:
        print("  [*] Running on CPU (TensorFlow configured and operational)")

    # Step 2: Check project core imports
    print("\n[2/5] Checking project core modules...")
    import base_models
    import action_predict
    import jaad_data
    import pie_data
    import utils
    from action_predict import action_prediction
    print("  [+] base_models imported successfully")
    print("  [+] action_predict imported successfully")
    print("  [+] jaad_data imported successfully")
    print("  [+] pie_data imported successfully")
    print("  [+] utils imported successfully")

    # Step 3: Check configuration files
    print("\n[3/5] Verifying configuration files...")
    default_config_path = os.path.join('config_files', 'configs_default.yaml')
    assert os.path.exists(default_config_path), f"Missing {default_config_path}"
    with open(default_config_path, 'r') as f:
        default_configs = yaml.safe_load(f)
    print(f"  [+] Loaded {default_config_path} ({len(default_configs)} sections)")

    ours_config_path = os.path.join('config_files', 'ours', 'MASK_PCPA_jaad_2d.yaml')
    assert os.path.exists(ours_config_path), f"Missing {ours_config_path}"
    with open(ours_config_path, 'r') as f:
        ours_configs = yaml.safe_load(f)
    print(f"  [+] Loaded {ours_config_path} (model: {ours_configs['model_opts']['model']})")

    # Step 4: Test model instantiations
    print("\n[4/5] Testing model architecture instantiation...")
    test_models = {
        'SingleRNN': {'num_hidden_units': 128},
        'SFRNN': {'num_hidden_units': 128},
        'PCPA': {'num_hidden_units': 128, 'backbone': 'c3d'},
        'PCPA_2D': {'num_hidden_units': 128, 'backbone': 'vgg'},
        'MASK_PCPA_4_2D': {'num_hidden_units': 128, 'backbone': 'vgg'},
    }
    for model_name, opts in test_models.items():
        cls = action_prediction(model_name)
        instance = cls(**opts)
        print(f"  [+] Instantiated model class '{model_name}': {type(instance).__name__}")

    # Step 5: Test Model Construction and Forward Pass (Smoke Test)
    print("\n[5/5] Testing Keras model compilation and forward pass...")
    # SingleRNN with bbox input
    single_rnn = action_prediction('SingleRNN')(num_hidden_units=64, cell_type='gru')
    dummy_params = {'data_sizes': [(16, 4)], 'data_types': ['bbox']}
    keras_model = single_rnn.get_model(dummy_params)
    dummy_input = np.random.uniform(0.0, 1.0, size=(2, 16, 4)).astype(np.float32)
    output = keras_model.predict(dummy_input, verbose=0)
    assert output.shape == (2, 1), f"Unexpected output shape: {output.shape}"
    print(f"  [+] SingleRNN forward pass successful! Output shape: {output.shape}")

    # Multi-stream input test (bbox + speed)
    multi_rnn = action_prediction('SingleRNN')(num_hidden_units=64, cell_type='gru')
    multi_params = {'data_sizes': [(16, 4), (16, 1)], 'data_types': ['bbox', 'speed']}
    keras_multi_model = multi_rnn.get_model(multi_params)
    dummy_bbox = np.random.uniform(0.0, 1.0, size=(2, 16, 4)).astype(np.float32)
    dummy_speed = np.random.uniform(0.0, 1.0, size=(2, 16, 1)).astype(np.float32)
    multi_output = keras_multi_model.predict([dummy_bbox, dummy_speed], verbose=0)
    assert multi_output.shape == (2, 1), f"Unexpected output shape: {multi_output.shape}"
    print(f"  [+] Multi-feature forward pass successful! Output shape: {multi_output.shape}")

    print("\n" + "=" * 60)
    print(" ALL BUILD AND VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)
    return 0

if __name__ == '__main__':
    sys.exit(run_tests())
