"""Role B: frozen MobileNetV2 then genuine last-20-layer fine-tuning."""
import numpy as np

from .config import CHECKPOINT_DIR, EPOCHS, LEARNING_RATES, RESULTS_DIR
from .data_preparation import tf_datasets
from .reproducibility import json_write, set_seed, timed_fit
from .scratch_model import augmentation


def build_pretrained():
    import tensorflow as tf
    layers = tf.keras.layers
    backbone = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3),
                                                  include_top=False, weights='imagenet')
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(96, 96, 3), name='rgb_0_255')
    x = augmentation()(inputs)
    # Exactly equivalent to MobileNetV2 preprocess_input(raw_0_255): x / 127.5 - 1.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name='mobilenet_preprocess')(x)
    x = backbone(x, training=False)  # Important: BN stays in inference mode in B0 and B1.
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(32, activation='relu', name='dense32')(x)
    x = layers.Dropout(0.2, name='dropout')(x)
    outputs = layers.Dense(5, activation='softmax', name='classification')(x)
    return tf.keras.Model(inputs, outputs, name='mobilenet_v2_classifier')


def find_backbone(model):
    import tensorflow as tf
    candidates = [layer for layer in model.layers
                  if isinstance(layer, tf.keras.Model) and 'mobilenet' in layer.name.lower()]
    if len(candidates) != 1:
        raise RuntimeError(f'Could not uniquely identify MobileNetV2 backbone: {candidates}')
    return candidates[0]


def configure_fine_tuning(model):
    import tensorflow as tf
    backbone = find_backbone(model)
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-20:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    if any(layer.trainable for layer in backbone.layers[:-20]):
        raise AssertionError('A non-last-20 backbone layer was unfrozen')
    if any(isinstance(layer, tf.keras.layers.BatchNormalization) and layer.trainable
           for layer in backbone.layers):
        raise AssertionError('Batch normalization must remain frozen')
    conv = [(layer.name, layer) for layer in backbone.layers[-20:]
            if layer.trainable and isinstance(layer, (tf.keras.layers.Conv2D,
                                                      tf.keras.layers.DepthwiseConv2D))]
    if not conv:
        raise RuntimeError('No trainable convolution in last 20 backbone layers')
    # Pick the latest genuinely unfrozen kernel, save for Frobenius change calculation.
    layer_name, layer = conv[-1]
    before = np.array(layer.get_weights()[0], copy=True)
    return layer_name, before


def train_transfer():
    import tensorflow as tf
    data = tf_datasets()
    print('\n--- Role B: B0 frozen backbone ---')
    set_seed()
    b0 = build_pretrained()
    assert not find_backbone(b0).trainable
    b0.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATES['B0']),
               loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    b0_meta = timed_fit(b0, data['train'], data['val'], name='B0', epochs=EPOCHS['B0'],
                        out_dir=RESULTS_DIR, learning_rate=LEARNING_RATES['B0'])
    print('\n--- Role B: B1 from BEST B0 checkpoint ---')
    b1 = tf.keras.models.load_model(str(CHECKPOINT_DIR / 'B0.keras'))
    layer_name, before = configure_fine_tuning(b1)
    b1.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATES['B1']),
               loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    b1_meta = timed_fit(b1, data['train'], data['val'], name='B1', epochs=EPOCHS['B1'],
                        out_dir=RESULTS_DIR, learning_rate=LEARNING_RATES['B1'],
                        extra={'initialized_from': 'B0.keras', 'kernel_checked': layer_name})
    best_b1 = tf.keras.models.load_model(str(CHECKPOINT_DIR / 'B1.keras'))
    after = np.array(find_backbone(best_b1).get_layer(layer_name).get_weights()[0])
    delta = float(np.linalg.norm((after - before).ravel(), ord=2))
    evidence = {'layer_name': layer_name, 'frobenius_weight_change': delta,
                'weight_shape': list(before.shape), 'before_norm': float(np.linalg.norm(before)),
                'after_norm': float(np.linalg.norm(after)), 'tolerance': 1e-10,
                'backbone_last_20_unfrozen_except_batchnorm': True,
                'b0_trainable_params': b0_meta['trainable_parameters'],
                'b1_trainable_params': b1_meta['trainable_parameters'],
                'b1_nontrainable_params': b1_meta['nontrainable_parameters']}
    json_write(RESULTS_DIR / 'fine_tuning_weight_change.json', evidence)
    if delta <= 1e-10:
        raise RuntimeError('Fine-tuning weight-change evidence missing! Investigate the model.')
    print('Verified fine-tuning kernel weight delta:', delta)
