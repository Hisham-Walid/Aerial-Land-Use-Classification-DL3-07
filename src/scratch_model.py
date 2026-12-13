"""Role A: scratch CNN and controlled dilation experiment."""
import csv

from .config import (CHECKPOINT_DIR, EPOCHS, FIGURES_DIR, LEARNING_RATES,
                     RESULTS_DIR, SEED, NUM_CLASSES)
from .data_preparation import tf_datasets
from .math_reference import scratch_reference_rows, scratch_parameter_total
from .reproducibility import set_seed, timed_fit


def augmentation(seed=SEED):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal', seed=seed),
        tf.keras.layers.RandomRotation(10.0 / 360.0, fill_mode='reflect', seed=seed + 1),
    ], name='train_only_augmentation')


def build_scratch(dilated=False):
    import tensorflow as tf
    layers = tf.keras.layers
    inp = tf.keras.Input(shape=(96, 96, 3), name='rgb_0_255')
    x = augmentation()(inp)
    x = layers.Rescaling(1. / 255, name='scratch_rescale')(x)
    x = layers.Conv2D(16, 3, padding='same', activation='relu', name='conv1')(x)
    x = layers.MaxPooling2D(pool_size=2, name='pool1')(x)
    x = layers.Conv2D(32, 3, padding='same', dilation_rate=2 if dilated else 1,
                      activation='relu', name='conv2')(x)
    x = layers.MaxPooling2D(pool_size=2, name='pool2')(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu', name='conv3')(x)
    x = layers.MaxPooling2D(pool_size=2, name='pool3')(x)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(32, activation='relu', name='dense32')(x)
    x = layers.Dropout(0.2, name='dropout')(x)
    prediction = layers.Dense(NUM_CLASSES, activation='softmax', name='classification')(x)
    return tf.keras.Model(inp, prediction, name='scratch_dilated' if dilated else 'scratch_standard')


def _write_math_tables():
    for dilated in (False, True):
        path = RESULTS_DIR / ('scratch_dilation_math.csv' if dilated else 'scratch_math.csv')
        with path.open('w', newline='', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            writer.writerow(['Layer', 'Output shape', 'Kernel/stride/padding/dilation', 'Parameters'])
            writer.writerows(scratch_reference_rows(dilated=dilated))
            writer.writerow(['TOTAL', '', '', scratch_parameter_total()])


def train_scratch():
    import tensorflow as tf
    _write_math_tables()
    for name, dilated in (('A', False), ('A-D', True)):
        print(f'\n--- Role A: {name} ---')
        set_seed()
        data = tf_datasets()  # Fresh seeded shuffle stream: match A/A-D image orders.
        model = build_scratch(dilated=dilated)
        assert model.count_params() == scratch_parameter_total() == 25829, model.count_params()
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATES[name]),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.summary()
        meta = timed_fit(model, data['train'], data['val'], name=name, epochs=EPOCHS[name],
                         out_dir=RESULTS_DIR, learning_rate=LEARNING_RATES[name],
                         extra={'dilated_second_conv': dilated, 'effective_second_kernel': 5 if dilated else 3})
        print('Saved validation-best:', CHECKPOINT_DIR / f'{name}.keras', meta['best_validation_epoch'])
    print('Scratch parameter equality:', scratch_parameter_total())
