
import argparse
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, callbacks, optimizers

def build_model(img_size=(224,224,3), base_trainable=False):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=img_size)
    base.trainable = base_trainable
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=base.input, outputs=outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),
                  loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

def get_generators(data_dir, img_size=(224,224), batch_size=32):
    train_aug = ImageDataGenerator(rescale=1./255,
                                   rotation_range=15,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   zoom_range=0.1,
                                   shear_range=0.05,
                                   horizontal_flip=True,
                                   validation_split=0.2)
    train_gen = train_aug.flow_from_directory(
        data_dir, target_size=img_size, batch_size=batch_size, class_mode='binary', subset='training'
    )
    val_gen = train_aug.flow_from_directory(
        data_dir, target_size=img_size, batch_size=batch_size, class_mode='binary', subset='validation'
    )
    return train_gen, val_gen

def main(args):
    data_dir = args.data_dir
    out_model = args.output_model
    batch_size = args.batch_size
    epochs = args.epochs
    img_size = (args.img_size, args.img_size)

    train_gen, val_gen = get_generators(data_dir, img_size=img_size, batch_size=batch_size)

    model = build_model(img_size=(*img_size,3), base_trainable=args.finetune)
    cb = [
        callbacks.ModelCheckpoint(out_model, save_best_only=True, monitor='val_auc', mode='max'),
        callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor='val_auc', mode='max'),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
    ]

    history = model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=cb)
    print('Training finished. Best model saved to', out_model)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='data', help='Folder with class subfolders: real/ and fake/')
    parser.add_argument('--output-model', type=str, default='model/fake_face_model.h5')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--finetune', action='store_true', help='Unfreeze base model for finetuning')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
    main(args)
