import argparse, json, sys, itertools
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def _normalize(name: str) -> str:
    return name.strip().lower().replace("-", "").replace("_", "")

def guess_class_dir_names(train_root: Path):
    wanted_order = ["glioma","meningioma","pituitary","notumor"]
    found = {k: None for k in wanted_order}
    for p in train_root.iterdir():
        if not p.is_dir(): continue
        n = _normalize(p.name)
        if   "glioma"     in n: found["glioma"]     = p.name
        elif "meningioma" in n: found["meningioma"] = p.name
        elif "pituitary"  in n: found["pituitary"]  = p.name
        elif ("notumor" in n) or ("notumour" in n) or ("not" in n and "tumor" in n):
            found["notumor"] = p.name
    missing = [k for k,v in found.items() if v is None]
    if missing:
        raise RuntimeError(f"Missing class folders: {missing}. In {train_root} saw: {[p.name for p in train_root.iterdir() if p.is_dir()]}")
    return [found[k] for k in wanted_order]

def build_datasets(data_root: Path, img_size=224, batch_size=32, seed=42):
    train_root = data_root / "Training"
    test_root  = data_root / "Testing"
    _ = guess_class_dir_names(train_root)  # validate structure early

    common = dict(
        label_mode="categorical",
        image_size=(img_size, img_size),
        shuffle=True,
        seed=seed,
        batch_size=batch_size
    )

    # IMPORTANT: capture class_names BEFORE prefetch/cache
    raw_train = tf.keras.preprocessing.image_dataset_from_directory(
        train_root, validation_split=0.2, subset="training", **common
    )
    raw_val = tf.keras.preprocessing.image_dataset_from_directory(
        train_root, validation_split=0.2, subset="validation", **common
    )
    raw_test = tf.keras.preprocessing.image_dataset_from_directory(
    test_root,
    labels="inferred",
    label_mode="categorical",   # <-- add this
    image_size=(img_size, img_size),
    shuffle=False,
    batch_size=batch_size,
)


    class_names = raw_train.class_names  # correct label order

    autotune = tf.data.AUTOTUNE
    train_ds = raw_train.cache().shuffle(1000).prefetch(autotune)
    val_ds   = raw_val.cache().prefetch(autotune)
    test_ds  = raw_test.cache().prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names

def build_model(num_classes, img_size=224, dropout=0.25, train_base=False):
    data_aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ], name="augmentation")

    preprocess = tf.keras.applications.efficientnet_v2.preprocess_input
    base = tf.keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3)
    )
    base.trainable = train_base  # start frozen

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = data_aug(inputs)
    x = preprocess(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="brainwaves_efficientnet")
    return model

def plot_confusion(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(cm, interpolation='nearest'); ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           ylabel='True', xlabel='Pred')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Path containing Training/ and Testing/")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--fine-tune", action="store_true", help="Unfreeze backbone for an extra stage")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(42)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    models_dir = Path("models"); models_dir.mkdir(exist_ok=True)

    train_ds, val_ds, test_ds, class_names = build_datasets(
        Path(args.data_root), img_size=args.img_size, batch_size=args.batch_size)

    model = build_model(len(class_names), img_size=args.img_size, train_base=False)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=models_dir/"brainwaves_ckpt.keras",
                                        monitor="val_accuracy", save_best_only=True)
    ]

    print("[Stage 1] Training classifier head...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune:
        print("[Stage 2] Fine-tuning the backbone...")
        for layer in model.layers:
            if "efficientnetv2" in layer.name:
                layer.trainable = True
        model.compile(optimizer=keras.optimizers.Adam(1e-5),
                      loss="categorical_crossentropy",
                      metrics=["accuracy", keras.metrics.AUC(name="auc")])
        model.fit(train_ds, validation_data=val_ds, epochs=max(3, args.epochs//3), callbacks=callbacks)

    print("[Eval] Testing set...")
    metrics = model.evaluate(test_ds, return_dict=True)
    print(metrics)

    # Detailed metrics
    y_true, y_pred = [], []
    for x, y in test_ds:
        p = model.predict(x, verbose=0)
        y_true.append(np.argmax(y.numpy(), axis=1))
        y_pred.append(np.argmax(p, axis=1))
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, class_names, Path("reports")/"confusion_matrix.png")

    # Save artifacts
    (Path("models")/"labels.json").write_text(json.dumps(class_names, indent=2))
    out_model = Path("models")/"brainwaves_efficientnet.keras"
    model.save(out_model)
    print(f"\nSaved model: {out_model}")
    print("Saved labels: models/labels.json")
    print("Confusion matrix: reports/confusion_matrix.png")

if __name__ == "__main__":
    sys.exit(main())
