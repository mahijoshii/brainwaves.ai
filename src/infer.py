import argparse, json, numpy as np, tensorflow as tf
from tensorflow import keras

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--img-size", type=int, default=224)
    args = ap.parse_args()

    class_names = json.load(open(args.labels, "r"))
    model = keras.models.load_model(args.model)

    img = keras.preprocessing.image.load_img(args.image, target_size=(args.img_size, args.img_size))
    x = keras.preprocessing.image.img_to_array(img)[None, ...]
    x = tf.keras.applications.efficientnet_v2.preprocess_input(x)

    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(-probs)

    print("Prediction probabilities:")
    for i in order:
        print(f"{class_names[i]:12s}: {probs[i]:.4f}")
    print(f"\nTOP-1: {class_names[order[0]]}")

if __name__ == "__main__":
    main()
