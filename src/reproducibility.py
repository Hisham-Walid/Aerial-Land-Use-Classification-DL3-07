"""Random seed, metadata and fixed, deterministic dataset construction."""
import json
import os
import platform
import time
from pathlib import Path

from .config import SEED


def set_seed(seed=SEED):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (RuntimeError, AttributeError, NotImplementedError):
        pass


def environment_info():
    import tensorflow as tf
    import tensorflow_datasets as tfds
    import numpy as np
    import sklearn
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'processor': platform.processor(), 'tensorflow': tf.__version__,
        'tensorflow_datasets': tfds.__version__, 'numpy': np.__version__,
        'sklearn': sklearn.__version__, 'seed': SEED,
        'gpu_devices': [x.name for x in tf.config.list_physical_devices('GPU')],
        'generated_utc': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
    }


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def timed_fit(model, train_ds, val_ds, *, name, epochs, out_dir, learning_rate, extra=None):
    """Always train all assigned epochs; save best VAL-loss checkpoint."""
    import tensorflow as tf
    from .config import CHECKPOINT_DIR
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINT_DIR / f'{name}.keras'
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss', mode='min',
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(out_dir / f'{name}_history.csv')),
    ]
    before = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)
    duration = time.perf_counter() - before
    losses = [float(x) for x in history.history['val_loss']]
    best_epoch = int(min(range(len(losses)), key=losses.__getitem__) + 1)
    metadata = {
        'model': name, 'epochs_completed': len(losses), 'best_validation_epoch': best_epoch,
        'best_validation_loss': min(losses), 'training_seconds': duration,
        'learning_rate': learning_rate, 'seed': SEED, 'checkpoint': str(checkpoint.relative_to(checkpoint.parent.parent)),
        'total_parameters': int(model.count_params()),
        'trainable_parameters': int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)),
        'nontrainable_parameters': int(sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)),
    }
    if extra:
        metadata.update(extra)
    json_write(out_dir / f'{name}_training.json', metadata)
    return metadata
