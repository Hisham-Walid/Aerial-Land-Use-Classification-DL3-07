"""Role C: faithful Grad-CAM for scratch Conv3 and nested MobileNetV2 Conv_1."""
import numpy as np

from .transfer_model import find_backbone


def _normalize_heatmap(conv_maps, conv_grad):
    import tensorflow as tf
    weights = tf.reduce_mean(conv_grad, axis=(0, 1))
    heat = tf.reduce_sum(conv_maps * weights[None, None, :], axis=-1)
    heat = tf.maximum(heat, 0)
    maximum = float(tf.reduce_max(heat))
    return (heat / maximum if maximum > 0 else heat).numpy()


def gradcam_scratch(model, image, class_index=None):
    import tensorflow as tf
    input_tensor = tf.convert_to_tensor(image[None], dtype=tf.float32)
    grad_model = tf.keras.Model(model.inputs, [model.get_layer('conv3').output, model.output])
    with tf.GradientTape() as tape:
        maps, probs = grad_model(input_tensor, training=False)
        chosen = int(tf.argmax(probs[0])) if class_index is None else int(class_index)
        score = probs[:, chosen]
    gradients = tape.gradient(score, maps)
    if gradients is None:
        raise RuntimeError('Scratch Grad-CAM gradients are disconnected')
    return _normalize_heatmap(maps[0], gradients[0]), probs.numpy()[0]


def gradcam_transfer(model, image, class_index=None):
    import tensorflow as tf
    backbone = find_backbone(model)
    last_conv = [layer for layer in backbone.layers if isinstance(layer, tf.keras.layers.Conv2D)][-1]
    extractor = tf.keras.Model(backbone.inputs, [last_conv.output, backbone.output])
    input_tensor = tf.convert_to_tensor(image[None], dtype=tf.float32)
    x = model.get_layer('mobilenet_preprocess')(input_tensor)
    with tf.GradientTape() as tape:
        maps, spatial_features = extractor(x, training=False)
        x = model.get_layer('gap')(spatial_features)
        x = model.get_layer('dense32')(x)
        x = model.get_layer('dropout')(x, training=False)
        probs = model.get_layer('classification')(x)
        chosen = int(tf.argmax(probs[0])) if class_index is None else int(class_index)
        score = probs[:, chosen]
    gradients = tape.gradient(score, maps)
    if gradients is None:
        raise RuntimeError('MobileNet Grad-CAM gradients are disconnected')
    return _normalize_heatmap(maps[0], gradients[0]), probs.numpy()[0]


def save_gradcam_figure(model, image, path, class_names, true_class, *, variant):
    import tensorflow as tf
    import matplotlib.pyplot as plt
    if variant == 'A':
        heatmap, probs = gradcam_scratch(model, image)
    elif variant == 'B1':
        heatmap, probs = gradcam_transfer(model, image)
    else:
        raise ValueError('Grad-CAM requested only for A and B1')
    heatmap = tf.image.resize(heatmap[..., None], [image.shape[0], image.shape[1]]).numpy()[..., 0]
    predicted = int(np.argmax(probs))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(np.clip(image / 255., 0, 1))
    axes[0].set_title('RGB test image')
    axes[1].imshow(np.clip(image / 255., 0, 1))
    axes[1].imshow(heatmap, cmap='jet', alpha=0.43, vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM overlay')
    for ax in axes:
        ax.axis('off')
    status = 'CORRECT' if predicted == true_class else 'WRONG'
    fig.suptitle(f'{variant} | {status} | True: {class_names[true_class]} | '
                 f'Pred: {class_names[predicted]} ({float(probs[predicted]):.1%})', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return {'variant': variant, 'true_label': class_names[true_class],
            'predicted_label': class_names[predicted],
            'confidence': float(probs[predicted]), 'status': status}
