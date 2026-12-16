from action_predict import action_prediction
from pie_data import PIE
from jaad_data import JAAD
import os
import sys
import yaml
import tensorflow as tf
# Configure GPU memory growth dynamically if available, otherwise fallback to CPU
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    print(f"Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print(f"Could not set memory growth on {gpu}: {e}")
else:
    print("No GPU detected or CUDA libraries not found. Running on CPU.")

def test_model(saved_files_path=None):

    with open(os.path.join(saved_files_path, 'configs.yaml'), 'r') as yamlfile:
        opts = yaml.safe_load(yamlfile)
    print(opts)
    model_opts = opts['model_opts']
    data_opts = opts['data_opts']
    net_opts = opts['net_opts']

    tte = model_opts['time_to_event'] if isinstance(model_opts['time_to_event'], int) else \
                model_opts['time_to_event'][1]
    data_opts['min_track_size'] = model_opts['obs_length'] + tte

    if model_opts['dataset'] == 'pie':
        path_pie = os.environ.get('PIE_PATH', os.path.abspath('./PIE'))
        imdb = PIE(data_path=path_pie)
    elif model_opts['dataset'] == 'jaad':
        path_jaad = os.environ.get('JAAD_PATH', os.path.abspath('./JAAD'))
        imdb = JAAD(data_path=path_jaad)
    else:
        raise ValueError("{} dataset is incorrect".format(model_opts['dataset']))

    method_class = action_prediction(model_opts['model'])(**net_opts)
    #beh_seq_train = imdb.generate_data_trajectory_sequence('train', **data_opts)
    #saved_files_path = method_class.train(beh_seq_train, **train_opts, model_opts=model_opts)

    beh_seq_test = imdb.generate_data_trajectory_sequence('test', **data_opts)
    acc, auc, f1, precision, recall = method_class.test(beh_seq_test, saved_files_path)
    print('test done')
    print(acc, auc, f1, precision, recall)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ['-h', '--help']:
        print("Usage: python test.py <saved_files_path>")
        sys.exit(0)
    saved_files_path = sys.argv[1]
    test_model(saved_files_path=saved_files_path)