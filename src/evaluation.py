"""Role C: four-model testing, clean/blur/gray, curves, timing and Grad-CAM.

Evaluation uses the fixed manifest and NEVER influences checkpoint selection.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

from .config import CHECKPOINT_DIR, FIGURES_DIR, MODELS, RESULTS_DIR, DATA_DIR
from .data_preparation import read_arrays
from .gradcam import save_gradcam_figure
from .reproducibility import json_write


def gaussian_blur_3x3(images, sigma=0.8):
    """Separable 3x3 Gaussian, reflect-boundary convolution; [0,255] floats."""
    from scipy.ndimage import convolve1d
    coords = np.arange(-1, 2, dtype=np.float32)
    kernel = np.exp(-(coords ** 2) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    out = convolve1d(images, weights=kernel, axis=1, mode='reflect')
    out = convolve1d(out, weights=kernel, axis=2, mode='reflect')
    return np.clip(out, 0, 255).astype('float32')


def grayscale_to_rgb(images):
    # A luminance-like RGB->gray transformation, repeated across channels.
    gray = np.dot(images[..., :3], np.array([0.299, 0.587, 0.114], dtype='float32'))
    return np.repeat(gray[..., None], 3, axis=-1).astype('float32')


def confusion_and_metrics(actual, predicted, class_names):
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)
    labels = np.arange(len(class_names))
    return {
        'accuracy': float(accuracy_score(actual, predicted)),
        'macro_f1': float(f1_score(actual, predicted, labels=labels,
                                   average='macro', zero_division=0)),
        'confusion': confusion_matrix(actual, predicted, labels=labels).tolist(),
        'per_class': classification_report(actual, predicted, labels=labels,
                                           target_names=class_names,
                                           output_dict=True, zero_division=0),
        'num_samples': len(actual),
    }


def cpu_latency_ms(model, images, warmup=10, iterations=100):
    import tensorflow as tf
    # Same fixed test images across all models; no batching; synchronize via .numpy().
    with tf.device('/CPU:0'):
        for i in range(warmup):
            model(tf.convert_to_tensor(images[i % len(images)][None], tf.float32),
                  training=False).numpy()
        durations = []
        for i in range(iterations):
            tensor = tf.convert_to_tensor(images[i % len(images)][None], tf.float32)
            start = time.perf_counter()
            model(tensor, training=False).numpy()
            durations.append(1000 * (time.perf_counter() - start))
    return {'mean_ms': float(np.mean(durations)), 'median_ms': float(np.median(durations)),
            'std_ms': float(np.std(durations)), 'iterations': iterations,
            'warmup': warmup, 'device': 'CPU:0'}


def _plot_confusion(conf, labels, model, view):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    matrix = np.asarray(conf)
    img = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=20)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > 10 else 'black')
    ax.set_xticks(range(5), labels=labels, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(5), labels=labels, fontsize=9)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title(f'{model} | {view} | Confusion matrix')
    fig.colorbar(img, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f'confusion_{model}_{view}.png', dpi=160)
    plt.close(fig)


def _plot_history(model_name):
    import matplotlib.pyplot as plt
    with (RESULTS_DIR / f'{model_name}_history.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    epochs = np.arange(1, len(rows) + 1)
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for label, key in (('Train', metric), ('Validation', f'val_{metric}')):
            ax.plot(epochs, [float(row[key]) for row in rows], marker='o', label=label)
        ax.set(xlabel='Epoch', ylabel=metric.title(), title=f'{model_name} | {metric.title()} learning curves')
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f'history_{model_name}_{metric}.png', dpi=170)
        plt.close(fig)


def _choose_shared_samples(a_preds, b_preds, y):
    """Try 2 cases correct for BOTH models and 2 incorrect for BOTH."""
    same_correct = np.flatnonzero((a_preds == y) & (b_preds == y)).tolist()
    same_wrong = np.flatnonzero((a_preds != y) & (b_preds != y)).tolist()
    chosen = [('shared_correct', i) for i in same_correct[:2]] + [
        ('shared_incorrect', i) for i in same_wrong[:2]]
    shortage = {'shared_correct': max(0, 2 - len(same_correct)),
                'shared_incorrect': max(0, 2 - len(same_wrong))}
    # If insufficient shared, include stable samples of interest and log whether
    # the model is correct separately. Never mislabel them as shared incorrect.
    if len(chosen) < 4:
        have = {idx for _, idx in chosen}
        for i in range(len(y)):
            if i in have:
                continue
            chosen.append(('additional_example', i))
            if len(chosen) == 4:
                break
    return chosen, shortage


def evaluate_all():
    import tensorflow as tf
    from .config import SEED
    from .reproducibility import environment_info
    arrays = read_arrays()
    x, y, indices = arrays['test']
    names = json.loads((DATA_DIR / 'class_names.json').read_text(encoding='utf-8'))
    views = {'clean': x, 'blur': gaussian_blur_3x3(x), 'grayscale': grayscale_to_rgb(x)}
    metadata = {'data': '100 locked held-out test images, 20 per class',
                'environment': environment_info(), 'model_results': {}}
    rows = []
    preds_by_model = {}
    for name in MODELS:
        checkpoint = CHECKPOINT_DIR / f'{name}.keras'
        if not checkpoint.exists():
            raise FileNotFoundError(f'Missing {checkpoint}; run training stages first.')
        print(f'\nEvaluating {name} on fixed held-out test set...')
        model = tf.keras.models.load_model(str(checkpoint), compile=False)
        history = json.loads((RESULTS_DIR / f'{name}_training.json').read_text())
        rec = {'training': history, 'views': {}}
        for view_name, images in views.items():
            probabilities = model.predict(images, batch_size=16, verbose=0)
            predicted = np.argmax(probabilities, axis=-1)
            m = confusion_and_metrics(y, predicted, names)
            rec['views'][view_name] = m
            _plot_confusion(m['confusion'], names, name, view_name)
            if view_name == 'clean':
                preds_by_model[name] = predicted
                with (RESULTS_DIR / f'predictions_{name}.csv').open('w', newline='', encoding='utf-8') as fp:
                    writer = csv.writer(fp)
                    writer.writerow(['tfds_index', 'true_label', 'predicted_label', 'confidence'])
                    for idx, actual, pred, probs in zip(indices, y, predicted, probabilities):
                        writer.writerow([int(idx), names[int(actual)], names[int(pred)],
                                         float(probs[int(pred)])])
        rec['latency'] = cpu_latency_ms(model, x, warmup=10, iterations=100)
        for view in ('blur', 'grayscale'):
            rec['views'][view]['accuracy_drop_pp'] = 100 * (
                rec['views']['clean']['accuracy'] - rec['views'][view]['accuracy'])
            rec['views'][view]['macro_f1_drop_pp'] = 100 * (
                rec['views']['clean']['macro_f1'] - rec['views'][view]['macro_f1'])
        metadata['model_results'][name] = rec
        for view, m in rec['views'].items():
            rows.append({'model': name, 'view': view,
                         'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                         'accuracy_drop_pp': m.get('accuracy_drop_pp', 0),
                         'macro_f1_drop_pp': m.get('macro_f1_drop_pp', 0),
                         'num_samples': m['num_samples'],
                         'total_params': history['total_parameters'],
                         'trainable_params_at_training': history['trainable_parameters'],
                         'nontrainable_params_at_training': history['nontrainable_parameters'],
                         'training_seconds': history['training_seconds'],
                         'best_validation_epoch': history['best_validation_epoch'],
                         'best_validation_loss': history['best_validation_loss'],
                         'cpu_latency_mean_ms': rec['latency']['mean_ms']})
        _plot_history(name)
    with (RESULTS_DIR / 'results.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chosen, shortage = _choose_shared_samples(preds_by_model['A'], preds_by_model['B1'], y)
    cam_evidence = {'sample_selection': [{'category': category, 'test_offset': int(offset),
                                          'tfds_index': int(indices[offset])}
                                         for category, offset in chosen],
                    'shared_sample_shortage': shortage, 'figures': []}
    for name in ('A', 'B1'):
        model = tf.keras.models.load_model(str(CHECKPOINT_DIR / f'{name}.keras'), compile=False)
        for category, i in chosen:
            output_path = FIGURES_DIR / f'gradcam_{name}_{category}_{int(indices[i])}.png'
            evidence = save_gradcam_figure(model, x[i], output_path, names, int(y[i]), variant=name)
            cam_evidence['figures'].append({'file': str(output_path.relative_to(output_path.parent.parent)),
                                            'tfds_index': int(indices[i]), **evidence})
    json_write(RESULTS_DIR / 'gradcam_evidence.json', cam_evidence)
    json_write(RESULTS_DIR / 'full_results.json', metadata)
    print('Wrote results/results.csv, full_results.json, figures and Grad-CAM evidence.')
    return metadata
