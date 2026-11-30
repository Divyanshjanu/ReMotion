"""
ReMotion - rep encoder: turns one rep [30 frames, 102 features] into a 64-number
"fingerprint" (embedding), so reps can be compared with a reference.

Trained with supervised contrastive learning (Khosla et al., 2020) on
IntelliRehabDS: reps of the same gesture done the same way (both correct, or
both incorrect) are pulled together, everything else is pushed apart. The
network is the same conv backbone as our 1D-CNN (Conv -> BN -> ReLU, so it can
also run on the Coral), without the softmax layer.

Then judging a rep needs no exercise-specific training:
    distance(rep, nearest reference rep) small -> done like the physio showed
    distance large                           -> something is off

From the ReMotion folder:
    python -m model.embedding        # trains on all of IntelliRehabDS and saves the encoder
"""
import argparse
import json
from pathlib import Path

import numpy as np

ENCODER_PATH = Path("model/saved_models/rep_encoder.keras")
EMBED_SIZE = 64


def build_encoder(window=30, features=102):
    """Conv backbone of model/train_1dcnn.py, ending in the 64-value global average pool."""
    import tensorflow as tf
    from model.train_1dcnn import build_model
    full = build_model(window, features, classes=2)
    return tf.keras.Model(full.inputs, full.layers[-3].output, name="rep_encoder")


def supcon_loss(z, y, temperature=0.1):
    """Supervised contrastive loss: every same-label pair in the batch is a positive."""
    import tensorflow as tf
    z = tf.math.l2_normalize(z, axis=1)
    logits = tf.matmul(z, z, transpose_b=True) / temperature
    n = tf.shape(z)[0]
    eye = tf.eye(n)
    positives = tf.cast(tf.equal(y[:, None], y[None, :]), tf.float32) - eye
    logits = logits - 1e9 * eye                                   # never compare a rep with itself
    log_prob = logits - tf.reduce_logsumexp(logits, axis=1, keepdims=True)
    count = tf.reduce_sum(positives, axis=1)
    return -tf.reduce_mean(tf.reduce_sum(positives * log_prob, axis=1) / tf.maximum(count, 1.0))


def train_encoder(X, y, epochs=30, batch=128, seed=1, verbose=False):
    """X [n, 30, 102], y [n] group ids (gesture x correct). Returns the trained encoder."""
    import tensorflow as tf
    from model.pretrain import augment
    tf.keras.utils.set_random_seed(seed)
    encoder = build_encoder(X.shape[1], X.shape[2])
    head = tf.keras.Sequential([tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(32)])
    optimizer = tf.keras.optimizers.Adam(1e-3)
    Xa, ya = augment(X, y, seed=seed)
    rng = np.random.default_rng(seed)

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = supcon_loss(head(encoder(xb, training=True), training=True), yb)
        variables = encoder.trainable_variables + head.trainable_variables
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    for epoch in range(epochs):
        order = rng.permutation(len(Xa))
        losses = [float(step(tf.constant(Xa[j]), tf.constant(ya[j])))
                  for j in np.array_split(order, max(1, len(order) // batch))]
        if verbose and (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}")
    return encoder           # the projection head is thrown away, as in SimCLR / SupCon


def embed(encoder, X):
    """Reps -> unit-length embeddings [n, 64]."""
    if len(X) == 0:
        return np.empty((0, EMBED_SIZE), dtype=np.float32)
    z = np.asarray(encoder(np.asarray(X, dtype=np.float32), training=False))
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def nearest_distance(z, reference):
    """Distance from each embedding in z to its closest reference embedding."""
    return np.min(np.linalg.norm(z[:, None, :] - reference[None, :, :], axis=2), axis=1)


def load_encoder(path=ENCODER_PATH):
    import tensorflow as tf
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run  python -m model.embedding  first")
    return tf.keras.models.load_model(path)


def main(folder, epochs):
    from model import intellirehab
    from model.pretrain import targets
    X, gesture, correct, subject = intellirehab.load(folder)
    print(f"Training the rep encoder on {len(X)} IntelliRehabDS reps from {len(set(subject))} people")
    encoder = train_encoder(X, targets(gesture, correct), epochs=epochs, verbose=True)
    ENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
    encoder.save(ENCODER_PATH)
    ENCODER_PATH.with_suffix(".json").write_text(json.dumps(
        {"trained_on": "IntelliRehabDS (Miron et al. 2021), CC BY 4.0", "reps": int(len(X)),
         "people": len(set(subject)), "epochs": epochs, "loss": "supervised contrastive"}, indent=2))
    print(f"Saved {ENCODER_PATH}")


if __name__ == "__main__":
    from model import intellirehab
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=intellirehab.DEFAULT_FOLDER)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    main(args.data, args.epochs)
