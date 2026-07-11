'''Class for the UQ-VAE when the posterior model possesses a diagonal covariance

In preparation for constructing the neural network, this code will:
    1) Construct the architecture list that stores the number of nodes in
       each layer of the neural network
    2) Construct the activations list that stores the activation function used at
       each layer
    3) Instantiate the Encoder class using the architecture and activations lists
    4) Instantiate the Decoder class using the architecture and activations lists

Inputs:
    - hyperp: dictionary storing set hyperparameter values
    - options: dictionary storing the set options
    - input_dimension: dimension of the input layer of the neural network
    - latent_dimension: dimension of the model posterior mean estimate output by
                        the encoder
    - kernel_initializer: probability density of the initial guess of the weights
    - bias_initializer: probability density of the initial guess of the biases
    - positivity constraint: function mapping to positive values. Use
                             tf.identity if positivity is not required

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
import tensorflow as tf
from tensorflow.keras.layers import Dense, Conv2D, Flatten
from tensorflow.keras.initializers import RandomNormal
import numpy as np
import pdb #Equivalent of keyboard in MATLAB, just add "pdb.set_trace()"

###############################################################################
#                           Variational Autoencoder                           #
###############################################################################
class VAE(tf.keras.Model):
    def __init__(self, hyperp, options,
                 input_dimensions, latent_dimensions,
                 kernel_initializer, bias_initializer,
                 positivity_constraint):
        super(VAE, self).__init__()

        #=== Define Architecture and Create Layer Storage ===#
        self.architecture = [input_dimensions] +\
                [hyperp.num_hidden_nodes_encoder]*hyperp.num_hidden_layers_encoder +\
                [latent_dimensions + latent_dimensions] +\
                [hyperp.num_hidden_nodes_decoder]*hyperp.num_hidden_layers_decoder +\
                [input_dimensions]

        #=== Define Other Attributes ===#
        self.options = options
        self.positivity_constraint = positivity_constraint
        self.activations = ['not required'] +\
                [hyperp.activation]*hyperp.num_hidden_layers_encoder +\
                ['linear'] +\
                [hyperp.activation]*hyperp.num_hidden_layers_decoder +\
                ['linear']

        #=== Encoder and Decoder ===#
        self.encoder = Encoder(options,
                               hyperp.num_hidden_layers_encoder + 1,
                               self.architecture, self.activations,
                               kernel_initializer, bias_initializer)
                               
        if getattr(self.options, 'model_aware', False) in [1, True]:
            self.decoder = Decoder(options,
                                   hyperp.num_hidden_layers_encoder + 1,
                                   self.architecture, self.activations,
                                   kernel_initializer, bias_initializer,
                                   len(self.architecture) - 1)

    def reparameterize(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return self.positivity_constraint(mean + eps * tf.exp(log_var * 0.5))

    def call(self, X):
        post_mean, log_post_var = self.encoder(X)
        if getattr(self.options, 'model_augmented', False) == True:
            return post_mean, log_post_var
        if getattr(self.options, 'model_aware', False) == True:
            z = self.reparameterize(post_mean, log_post_var)
            likelihood_mean = self.decoder(z)
            return likelihood_mean

    # =========================================================================
    # 🌟 新增接口：面向预测绘图脚本的鲁棒加载与脱钩推理
    # =========================================================================
    def load_weights_robust(self, filepath):
        """兼容 TensorFlow 各种检查点格式的安全加载接口"""
        self.load_weights(filepath).expect_partial()

    def predict_numpy(self, x_numpy):
        """吃进 NumPy 观测向量，在纯 TensorFlow 内部完成前向推理，吐出干净的 NumPy 预测解"""
        x_tensor = tf.convert_to_tensor(x_numpy, dtype=tf.float32)
        post_mean, log_post_var = self.encoder(x_tensor)
        return post_mean.numpy(), log_post_var.numpy()


###############################################################################
#                                   Encoder                                   #
###############################################################################
class Encoder(tf.keras.layers.Layer):
    def __init__(self, options, truncation_layer, architecture, activations, kernel_initializer, bias_initializer):
        super(Encoder, self).__init__()
        self.options = options
        self.truncation_layer = truncation_layer
        self.hidden_layers_encoder = [] 

        for l in range(1, truncation_layer+1):
            k_init = kernel_initializer if kernel_initializer is not None else 'glorot_uniform'
            b_init = bias_initializer if bias_initializer is not None else 'zeros'
            
            hidden_layer_encoder = tf.keras.layers.Dense(units = architecture[l],
                                                         activation = activations[l],
                                                         use_bias = True,
                                                         kernel_initializer = k_init,
                                                         bias_initializer = b_init,
                                                         name = "W" + str(l))
            self.hidden_layers_encoder.append(hidden_layer_encoder)

    def call(self, X):
        for idx, hidden_layer in enumerate(self.hidden_layers_encoder):
            if getattr(self.options, 'resnet', False) == True and 0 < idx < self.truncation_layer-1:
                X += hidden_layer(X)
            else:
                X = hidden_layer(X)
        post_mean, log_post_var = tf.split(X, num_or_size_splits=2, axis=1)
        return post_mean, log_post_var


###############################################################################
#                                   Decoder                                   #
###############################################################################
class Decoder(tf.keras.layers.Layer):
    def __init__(self, options, truncation_layer, architecture, activations, kernel_initializer, bias_initializer, last_layer_index):
        super(Decoder, self).__init__()
        self.options = options
        self.truncation_layer = truncation_layer
        self.last_layer_index = last_layer_index
        self.hidden_layers_decoder = [] 

        for l in range(truncation_layer+1, last_layer_index+1):
            k_init = kernel_initializer if kernel_initializer is not None else 'glorot_uniform'
            b_init = bias_initializer if bias_initializer is not None else 'zeros'
            
            hidden_layer_decoder = tf.keras.layers.Dense(units = architecture[l],
                                                         activation = activations[l],
                                                         use_bias = True,
                                                         kernel_initializer = k_init,
                                                         bias_initializer = b_init,
                                                         name = "W" + str(l))
            self.hidden_layers_decoder.append(hidden_layer_decoder)

    def call(self, X):
        for idx, hidden_layer in enumerate(self.hidden_layers_decoder):
            if getattr(self.options, 'resnet', False) == True and self.truncation_layer < idx + self.truncation_layer < self.last_layer_index-1:
                X += hidden_layer(X)
            else:
                X = hidden_layer(X)
        return X
