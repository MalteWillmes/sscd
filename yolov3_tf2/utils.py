import tensorflow as tf


def _keras2_checkpoint_keys(model, prefix=''):
    # Keras 2 stored each layer with weights as `layer_with_weights-N` (N counting
    # weighted layers in model.layers order), recursing into nested models
    idx = 0
    for layer in model.layers:
        if not layer.weights:
            continue
        path = '{}layer_with_weights-{}/'.format(prefix, idx)
        idx += 1
        if isinstance(layer, tf.keras.Model):
            yield from _keras2_checkpoint_keys(layer, path)
        else:
            for var in layer.weights:
                yield '{}{}/.ATTRIBUTES/VARIABLE_VALUE'.format(path, var.name), var


def load_keras2_checkpoint(model, checkpoint_path):
    """Load a checkpoint written by Keras 2 `model.save_weights()` into a Keras 3
    model, which cannot read it itself. Returns the number of variables loaded;
    fails if any is missing or mis-shaped."""
    reader = tf.train.load_checkpoint(checkpoint_path)
    shapes = reader.get_variable_to_shape_map()
    pairs = list(_keras2_checkpoint_keys(model))
    missing = [key for key, _ in pairs if key not in shapes]
    if missing:
        raise ValueError('{} of {} model variables not found in checkpoint {} '
                         '(first: {})'.format(len(missing), len(pairs),
                                              checkpoint_path, missing[0]))
    for key, var in pairs:
        value = reader.get_tensor(key)
        if tuple(value.shape) != tuple(var.shape):
            raise ValueError('shape mismatch for {}: checkpoint {} vs model {}'
                             .format(key, value.shape, tuple(var.shape)))
        var.assign(value)
    return len(pairs)
