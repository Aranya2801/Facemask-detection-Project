import os

from .config import IMG_SIZE, ROOT

WEIGHTS_DIR = ROOT / "weights"
# keras downloads these from storage.googleapis.com; same files are on GitHub
# releases of the original port, which is handy behind restrictive firewalls
WEIGHTS_URL = ("https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/download/v1.1/"
               "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_{alpha}_{res}_no_top.h5")


def imagenet_weights(alpha=1.0, res=224):
    """Local path to MobileNetV2 ImageNet weights, downloading if needed."""
    name = f"mobilenet_v2_weights_tf_dim_ordering_tf_kernels_{alpha}_{res}_no_top.h5"
    path = WEIGHTS_DIR / name
    if not path.exists():
        import urllib.request
        WEIGHTS_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL.format(alpha=alpha, res=res), path)
    return str(path)


def build_mobilenetv2(num_classes=3, size=IMG_SIZE, alpha=1.0, dropout=0.3,
                      train_from_block=None, weights="imagenet"):
    """MobileNetV2 backbone + small head. Outputs logits.

    train_from_block: None -> backbone frozen; int k -> layers from block_k on
    are trainable (BatchNorm layers stay frozen, which matters with batch 32
    on a small dataset).
    """
    import keras
    from keras import layers

    if weights == "imagenet":
        res = 160 if size <= 160 else 224
        weights = imagenet_weights(alpha, res if alpha == 1.0 else 224)
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), alpha=alpha,
                                          include_top=False, weights=weights)
    base.trainable = train_from_block is not None
    if train_from_block is not None:
        on = False
        for layer in base.layers:
            if layer.name.startswith(f"block_{train_from_block}_"):
                on = True
            layer.trainable = on and not isinstance(layer, layers.BatchNormalization)

    inp = keras.Input((size, size, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, name="logits")(x)
    return keras.Model(inp, out, name=f"mobilenetv2_{alpha}")


def build_small_cnn(num_classes=3, size=64, input_size=IMG_SIZE):
    """The 2-conv CNN from the first notebook, kept as a from-scratch baseline.
    Takes the same 128px input as everything else and works at 64px inside."""
    import keras
    from keras import layers
    inp = keras.Input((input_size, input_size, 3))
    x = layers.Resizing(size, size)(inp)
    x = layers.Conv2D(32, 3, activation="relu")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(32, 3, activation="relu")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(num_classes)(x)
    return keras.Model(inp, out, name="small_cnn")


def quiet_tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import logging
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", module="keras")
