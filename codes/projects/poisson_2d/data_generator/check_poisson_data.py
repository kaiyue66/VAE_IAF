"""检查 data_generator 与训练端 Poisson 2D 路径是否一致。"""
import os
import sys
import yaml

PROJECT_DIR = '/home/jlzhao/uq-vae/codes/projects/poisson_2d'
SRC_DIR = '/home/jlzhao/uq-vae/codes/src'
DATA_GENERATOR_DIR = os.path.join(PROJECT_DIR, 'data_generator')
UTILS_DIR = os.path.join(PROJECT_DIR, 'utils_project')

sys.path.insert(0, SRC_DIR)
sys.path.insert(0, DATA_GENERATOR_DIR)
from filepaths import FilePaths

sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, UTILS_DIR)
from utils_project.filepaths_project import FilePathsProject


class Options:
    """将 YAML 配置转成路径类需要的属性对象。"""
    def __init__(self, options_file):
        self.options_file = options_file
        with open(options_file, 'r') as f:
            opt = yaml.safe_load(f)
        for key, val in opt.items():
            setattr(self, key, val)
        self.generate_train_data = True
        self.generate_test_data = False


def compare_paths(options_file):
    options = Options(options_file)
    data_paths = FilePaths(options)
    train_paths = FilePathsProject(options)

    pairs = {
            'directory_dataset': (data_paths.directory_dataset,
                                  train_paths.directory_dataset),
            'obs_indices': (data_paths.obs_indices, train_paths.obs_indices),
            'parameter_train': (data_paths.parameter_train,
                                train_paths.parameter_train),
            'state_obs_train': (data_paths.state_obs_train,
                                train_paths.state_obs_train),
            'parameter_test': (data_paths.parameter_test,
                               train_paths.parameter_test),
            'state_obs_test': (data_paths.state_obs_test,
                               train_paths.state_obs_test),
            'prior_mean': (data_paths.prior_mean, train_paths.prior_mean),
            'prior_covariance_inverse': (
                    data_paths.prior_covariance_inverse,
                    train_paths.prior_covariance_inverse),
            'prestiffness': (data_paths.prestiffness,
                             train_paths.prestiffness),
            'load_vector': (data_paths.load_vector,
                            train_paths.load_vector),
            'boundary_matrix': (data_paths.boundary_matrix,
                                train_paths.boundary_matrix),
    }

    print('\noptions_file: %s' % options_file)
    all_match = True
    for name, (left, right) in pairs.items():
        left_abs = os.path.abspath(left)
        right_abs = os.path.abspath(right)
        match = left_abs == right_abs
        all_match = all_match and match
        print('%-28s %s' % (name, 'PASS' if match else 'FAIL'))
        print('  data_generator: %s' % left_abs)
        print('  utils_project:   %s' % right_abs)
    return all_match


def main():
    config_dir = os.path.join(PROJECT_DIR, 'config_files')
    results = []
    for filename in ('options_vae.yaml', 'options_vaeiaf.yaml'):
        results.append(compare_paths(os.path.join(config_dir, filename)))

    print('\nOVERALL: %s' % ('PASS' if all(results) else 'FAIL'))


if __name__ == '__main__':
    main()
