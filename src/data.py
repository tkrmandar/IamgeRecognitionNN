import os
import argparse
import numpy as np
import tensorflow as tf

layers = tf.keras.layers
models = tf.keras.models
optimizers = tf.keras.optimizers
callbacks = tf.keras.callbacks

cifar10 = tf.keras.datasets.cifar10
to_categorical = tf.keras.utils.to_categorical
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

from sklearn.model_selection import train_test_split

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_and_preview():
    """Load CIFAR-10 and print basic info."""
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    print("Loaded CIFAR-10:")
    print(f"  x_train: {x_train.shape}, dtype={x_train.dtype}")
    print(f"  y_train: {y_train.shape}, unique labels: {np.unique(y_train)}")
    print(f"  x_test:  {x_test.shape}")
    return (x_train, y_train), (x_test, y_test)


def preprocess(x, normalize=True):
    x = x.astype("float32")
    if normalize:
        x /= 255.0
    return x


def prepare_data(test_size=0.1, random_state=42):
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = preprocess(x_train)
    x_test = preprocess(x_test)
    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=test_size, random_state=random_state, stratify=np.argmax(y_train, axis=1)
    )

    print(f"Shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}")
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def get_augmentation_generator():
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='reflect'
    )
    return datagen


def build_model(input_shape=(32, 32, 3), num_classes=10, dropout_rate=0.5):
    """Builds a CNN with BatchNorm, ReLU and Dropout. Returns a compiled model."""
    model = models.Sequential()

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    # Block 4
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 5 -> final conv block (this is the 5th conv layer block)
    model.add(layers.Conv2D(256, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate))

    model.add(layers.Flatten())
    model.add(layers.Dense(512))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(num_classes, activation='softmax'))

    # Compile
    opt = optimizers.Adam()
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def get_callbacks(logdir='logs', checkpoint_path='best_model.h5'):
    tb = callbacks.TensorBoard(log_dir=logdir)
    mc = callbacks.ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True)
    rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
    es = callbacks.EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True)
    return [tb, mc, rl, es]


def train(model, x_train, y_train, x_val, y_val, batch_size=64, epochs=30, use_aug=True, logdir='logs'):
    steps_per_epoch = len(x_train) // batch_size
    cb = get_callbacks(logdir=logdir)

    if use_aug:
        datagen = get_augmentation_generator()
        datagen.fit(x_train)
        history = model.fit(
            datagen.flow(x_train, y_train, batch_size=batch_size),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=cb
        )
    else:
        history = model.fit(
            x_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=cb
        )
    return history


def parse_args_and_run():
    parser = argparse.ArgumentParser(description='Step 1: Setup & Data Loading for CIFAR-10 CNN')
    parser.add_argument('--show-summary', action='store_true', help='Load data and show model summary')
    parser.add_argument('--train', action='store_true', help='Train the model immediately')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--no-aug', dest='use_aug', action='store_false', help='Disable augmentation')
    parser.add_argument('--logdir', type=str, default='logs')
    parser.add_argument('--checkpoint', type=str, default='best_model.h5')

    args = parser.parse_args()

    if args.show_summary:
        load_and_preview()

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = prepare_data()
    model = build_model()

    if args.show_summary:
        model.summary()

    if args.train:
        print('Starting training...')
        train(model, x_train, y_train, x_val, y_val, batch_size=args.batch_size, epochs=args.epochs, use_aug=args.use_aug, logdir=args.logdir)
        print('Training finished. Best model saved to', args.checkpoint)


if __name__ == '__main__':
    parse_args_and_run()
