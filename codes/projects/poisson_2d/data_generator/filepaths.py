'''Constructs project specific filepaths for Poisson 2D data generation.'''
import os
import sys

sys.path.insert(0, '/home/jlzhao/uq-vae/codes/src')
from utils_io.value_to_string import value_to_string


class FilePaths:
    def __init__(self, options):
        project_name = 'poisson_2D_'
        data_options = 'n%d' % (options.parameter_dimensions)
        dataset_kind = self._dataset_kind(options)
        self.directory_dataset = os.path.join(
                '/home/jlzhao/uq-vae/datasets/poisson_2d',
                dataset_kind) + '/'
        os.makedirs(self.directory_dataset, exist_ok=True)

        prior_string_reg = self._prior_string(options, 'reg')
        prior_string_train = self._prior_string(options, 'train')
        prior_string_test = self._prior_string(options, 'test')

        self.obs_indices = (
                self.directory_dataset + project_name +
                'obs_indices_o%d_' % options.num_obs_points + data_options)

        self.parameter_train = (
                self.directory_dataset + project_name +
                'parameter_train_d%d_' % options.num_data_train_load +
                data_options + '_' + prior_string_train)
        self.parameter_test = (
                self.directory_dataset + project_name +
                'parameter_test_d%d_' % options.num_data_test_load +
                data_options + '_' + prior_string_test)

        self.state_full_train = (
                self.directory_dataset + project_name +
                'state_full_train_d%d_' % options.num_data_train_load +
                data_options + '_' + prior_string_train)
        self.state_full_test = (
                self.directory_dataset + project_name +
                'state_full_test_d%d_' % options.num_data_test_load +
                data_options + '_' + prior_string_test)
        self.state_obs_train = (
                self.directory_dataset + project_name +
                'state_obs_train_o%d_d%d_' %
                (options.num_obs_points, options.num_data_train_load) +
                data_options + '_' + prior_string_train)
        self.state_obs_test = (
                self.directory_dataset + project_name +
                'state_obs_test_o%d_d%d_' %
                (options.num_obs_points, options.num_data_test_load) +
                data_options + '_' + prior_string_test)

        self.prior_string_reg = prior_string_reg
        self.prior_mean = (
                self.directory_dataset + 'prior_mean_' +
                data_options + '_' + prior_string_reg)
        self.prior_covariance = (
                self.directory_dataset + 'prior_covariance_' +
                data_options + '_' + prior_string_reg)
        self.prior_covariance_inverse = (
                self.directory_dataset + 'prior_covariance_inverse_' +
                data_options + '_' + prior_string_reg)
        self.prior_covariance_cholesky = (
                self.directory_dataset + 'prior_covariance_cholesky_' +
                data_options + '_' + prior_string_reg)
        self.prior_covariance_cholesky_inverse = (
                self.directory_dataset + 'prior_covariance_cholesky_inverse_' +
                data_options + '_' + prior_string_reg)

        self.premass = self.directory_dataset + 'premass_' + data_options
        self.prestiffness = self.directory_dataset + 'prestiffness_' + data_options
        self.boundary_matrix = self.directory_dataset + 'boundary_matrix_' + data_options
        self.load_vector = self.directory_dataset + 'load_vector_' + data_options

        if getattr(options, 'generate_test_data', False):
            self.parameter = self.parameter_test
            self.state_full = self.state_full_test
            self.state_obs = self.state_obs_test
        else:
            self.parameter = self.parameter_train
            self.state_full = self.state_full_train
            self.state_obs = self.state_obs_train

        self.obs_points = os.path.join(self.directory_dataset, 'obs_points.csv')
        self.directory_figures = 'Figures/'

    def _dataset_kind(self, options):
        if getattr(options, 'posterior_iaf', False) or hasattr(options, 'iaf_lstm_update'):
            return 'vaeiaf'
        return 'vae'

    def _prior_string(self, options, split):
        if self._get_bool(options, 'prior_type_blp_' + split):
            return self.prior_string_blp(
                    'blp',
                    self._get(options, 'prior_mean_blp_' + split),
                    self._get(options, 'prior_gamma_blp_' + split),
                    self._get(options, 'prior_delta_blp_' + split))

        if self._get_bool(options, 'prior_type_AC_' + split):
            return self.prior_string_AC(
                    'AC',
                    self._get(options, 'prior_mean_AC_' + split),
                    self._get(options, 'prior_variance_AC_' + split),
                    self._get(options, 'prior_corr_AC_' + split))

        if self._get_bool(options, 'prior_type_matern_' + split):
            return self.prior_string_matern(
                    'matern',
                    self._get(options, 'prior_kern_type_' + split),
                    self._get(options, 'prior_cov_length_' + split))

        raise ValueError('No prior type configured for %s split.' % split)

    def _get(self, options, name):
        return getattr(options, name)

    def _get_bool(self, options, name):
        return bool(getattr(options, name, False))

    def prior_string_blp(self, prior_type, mean, gamma, delta):
        return '%s_%s_%s_%s' % (
                prior_type,
                value_to_string(mean),
                value_to_string(gamma),
                value_to_string(delta))

    def prior_string_AC(self, prior_type, mean, variance, corr):
        return '%s_%s_%s_%s' % (
                prior_type,
                value_to_string(mean),
                value_to_string(variance),
                value_to_string(corr))

    def prior_string_matern(self, prior_type, kern_type, cov_length):
        return '%s_%s_%s' % (
                prior_type,
                kern_type,
                value_to_string(cov_length))
