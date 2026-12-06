import os
import argparse
import csv
import json
from pathlib import Path
from contextlib import redirect_stdout

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Select the backend before importing Keras.
os.environ['KERAS_BACKEND'] = 'torch'

import keras
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from keras.models import Sequential, load_model
from keras.layers import Input, Conv2D, MaxPooling2D
from keras.layers import Activation, Dropout, Flatten, Dense
from keras.layers import BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset'
RESULTS = ROOT / 'results'
CLASSES = ['cloudy', 'desert', 'green_area', 'water']
IMAGE_SIZE = (128, 128)
EPOCHS = 155
PATIENCE = 10
SEED = 42

# Each experiment changes only one setting from the baseline.
EXPERIMENTS = {
    'baseline':      {'learning_rate': 0.001,  'batch_size': 32, 'dropout': 0.5},
    'learning_rate': {'learning_rate': 0.0005, 'batch_size': 32, 'dropout': 0.5},
    'batch_size':    {'learning_rate': 0.001,  'batch_size': 64, 'dropout': 0.5},
    'dropout':       {'learning_rate': 0.001,  'batch_size': 32, 'dropout': 0.25}
}


def load_images(split, batch_size):
    # Only training images are augmented.
    image_transforms = [transforms.Resize(IMAGE_SIZE)]
    if split == 'training':
        image_transforms.append(transforms.RandomAffine(
            degrees=45,
            shear=0.2,
            scale=(0.8, 1.2),
            interpolation=transforms.InterpolationMode.BILINEAR
        ))

    # Normalize to 0-1 and move RGB channels to the last dimension.
    image_transforms.append(transforms.ToTensor())
    image_transforms.append(transforms.Lambda(lambda image: image.permute(1, 2, 0)))

    # Use one-hot labels for categorical cross-entropy.
    images = datasets.ImageFolder(
        str(DATASET / split),
        transform=transforms.Compose(image_transforms),
        target_transform=lambda label: torch.nn.functional.one_hot(
            torch.tensor(label), num_classes=len(CLASSES)
        ).float()
    )
    if images.classes != CLASSES:
        raise ValueError(f'Unexpected classes in {split}: {images.classes}')

    print(f'{split}: {len(images)} images, {len(images.classes)} classes')
    return DataLoader(
        images,
        batch_size=batch_size,
        shuffle=(split == 'training'),
        num_workers=0
    )


def build_model(learning_rate, dropout):
    # Keep the three convolutional blocks from the professor's sample.
    model = Sequential()
    model.add(Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)))

    model.add(Conv2D(32, (3, 3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(128, (3, 3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(128))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(dropout))
    model.add(Dense(len(CLASSES)))
    model.add(Activation('softmax'))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def save_graphs(history, folder):
    epochs = range(1, len(history['loss']) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['accuracy'], label='Training')
    plt.plot(epochs, history['val_accuracy'], label='Validation')
    plt.title('Model accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(folder / 'accuracy.png', dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['loss'], label='Training')
    plt.plot(epochs, history['val_loss'], label='Validation')
    plt.title('Model loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(folder / 'loss.png', dpi=200)
    plt.close()


def train_model(name):
    settings = EXPERIMENTS[name]
    folder = RESULTS / name
    if folder.exists():
        raise FileExistsError(f'{folder} already exists. Rename it before rerunning.')

    # Start each experiment with a new model and the same seed.
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    train_generator = load_images('training', settings['batch_size'])
    validation_generator = load_images('validation', settings['batch_size'])
    model = build_model(settings['learning_rate'], settings['dropout'])

    check_model_device(model)
    folder.mkdir(parents=True)
    print(f'\nExperiment: {name}')
    print(settings)
    print('Keras:', keras.__version__)
    print('Backend:', keras.backend.backend())
    print('PyTorch:', torch.__version__)
    print('GPU:', torch.cuda.get_device_name(0))
    print('Model device:', model.weights[0].value.device)
    model.summary()
    with open(folder / 'model_summary.txt', 'w', encoding='utf-8') as file:
        with redirect_stdout(file):
            model.summary()

    checkpoint = ModelCheckpoint(
        str(folder / 'best_model.keras'),
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    )
    logger = CSVLogger(str(folder / 'training_log.csv'))

    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stopping, logger],
        verbose=2
    ).history

    save_graphs(history, folder)

    # Use the validation accuracy from the same epoch as the best loss.
    best_loss = min(history['val_loss'])
    best_index = history['val_loss'].index(best_loss)
    summary = {
        'experiment': name,
        'learning_rate': settings['learning_rate'],
        'batch_size': settings['batch_size'],
        'dropout': settings['dropout'],
        'epochs_trained': len(history['loss']),
        'best_epoch': best_index + 1,
        'training_accuracy': float(history['accuracy'][best_index]),
        'training_loss': float(history['loss'][best_index]),
        'validation_accuracy': float(history['val_accuracy'][best_index]),
        'validation_loss': float(best_loss),
        'total_parameters': model.count_params(),
        'backend': keras.backend.backend(),
        'keras_version': keras.__version__,
        'torch_version': torch.__version__
    }
    if not (folder / 'best_model.keras').is_file():
        raise RuntimeError('No best model was saved. Check the training log.')

    with open(folder / 'run_summary.json', 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=4)

    print(f'\nBest epoch: {summary["best_epoch"]}')
    print(f'Validation loss: {best_loss:.6f}')
    print(f'Validation accuracy: {summary["validation_accuracy"]:.2%}')
    print(f'Results saved in {folder}')


def test_best_model():
    folder = RESULTS / 'final_evaluation'
    if folder.exists():
        raise FileExistsError('Final evaluation already exists. Do not reuse the test set for tuning.')

    summaries = []
    best = None
    for name in EXPERIMENTS:
        run_folder = RESULTS / name
        if not (run_folder / 'run_summary.json').is_file() or not (run_folder / 'best_model.keras').is_file():
            raise FileNotFoundError(f'Complete the {name} experiment first.')
        with open(run_folder / 'run_summary.json', encoding='utf-8') as file:
            summary = json.load(file)
        if summary.get('backend') != 'torch':
            raise ValueError(f'{name} was not trained with the PyTorch backend.')
        summaries.append(summary)
        if best is None or summary['validation_loss'] < best['validation_loss']:
            best = summary

    # Select the model using validation results before accessing test images.
    folder.mkdir(parents=True)
    with open(folder / 'experiment_comparison.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print('\nExperiment comparison:')
    print(f'{"Experiment":<16}{"Best epoch":>12}{"Val loss":>12}{"Val accuracy":>15}')
    for summary in summaries:
        print(f'{summary["experiment"]:<16}{summary["best_epoch"]:>12}'
              f'{summary["validation_loss"]:>12.6f}{summary["validation_accuracy"]:>15.2%}')

    print(f'\nSelected model: {best["experiment"]}')
    model = load_model(str(RESULTS / best['experiment'] / 'best_model.keras'))
    check_model_device(model)
    test_generator = load_images('testing', best['batch_size'])
    scores = model.evaluate(test_generator, return_dict=True, verbose=2)

    result = {
        'selected_experiment': best['experiment'],
        'best_epoch': best['best_epoch'],
        'selection_metric': 'lowest validation loss',
        'test_images': len(test_generator.dataset),
        'test_loss': float(scores['loss']),
        'test_accuracy': float(scores['accuracy'])
    }
    with open(folder / 'test_results.json', 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=4)

    print(f'Test images: {result["test_images"]}')
    print(f'Test loss: {result["test_loss"]:.6f}')
    print(f'Test accuracy: {result["test_accuracy"]:.2%}')
    print(f'Results saved in {folder}')


def check_model_device(model):
    if model.weights[0].value.device.type != 'cuda':
        raise RuntimeError('The model is not on the GPU. Check the CUDA environment.')


def main():
    parser = argparse.ArgumentParser(description='Satellite image classification')
    parser.add_argument('experiment', choices=list(EXPERIMENTS) + ['test'])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available. Activate the GPU-enabled environment.')

    if args.experiment == 'test':
        test_best_model()
    else:
        train_model(args.experiment)


if __name__ == '__main__':
    main()
