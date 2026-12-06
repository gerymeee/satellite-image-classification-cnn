import csv
import hashlib
import random
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'archive.zip'
DATASET = ROOT / 'dataset'
REPORTS = ROOT / 'preprocessing_results'

CLASSES = ['cloudy', 'desert', 'green_area', 'water']
IMAGE_SIZE = (128, 128)
SEED = 42


def pixel_hash(image):
    # Include the dimensions so differently sized images cannot match by bytes alone.
    data = str(image.size).encode() + image.tobytes()
    return hashlib.sha256(data).hexdigest()


def save_csv(filename, columns, rows):
    with open(REPORTS / filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def read_images():
    images = {}
    counts = {}
    for label in CLASSES:
        images[label] = []
        counts[label] = 0

    seen_originals = {}
    seen_resized = {}
    duplicates = []
    corrupt = []

    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            path = Path(name)
            label = path.parent.name
            if label not in CLASSES:
                continue
            if path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue

            counts[label] += 1
            try:
                with Image.open(BytesIO(archive.read(name))) as raw:
                    original = ImageOps.exif_transpose(raw).convert('RGB')
                    resized = original.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
            except (OSError, ValueError) as error:
                corrupt.append([name, str(error)])
                continue

            original_hash = pixel_hash(original)
            resized_hash = pixel_hash(resized)

            # Check duplicates before and after resizing.
            match = seen_originals.get(original_hash)
            reason = 'Identical original RGB pixels'
            if match is None:
                match = seen_resized.get(resized_hash)
                reason = 'Identical resized RGB pixels'

            if match is not None:
                kept_name, kept_label = match
                if kept_label != label:
                    raise ValueError(f'Conflicting labels: {name} and {kept_name}')
                duplicates.append([name, kept_name, reason])
                continue

            seen_originals[original_hash] = (name, label)
            seen_resized[resized_hash] = (name, label)
            images[label].append((name, resized))

    return images, counts, duplicates, corrupt


def split_images(images):
    rng = random.Random(SEED)
    splits = {}

    for label in CLASSES:
        items = images[label]
        rng.shuffle(items)
        total = len(items)
        validation_count = max(1, round(total * 0.10))
        testing_count = max(1, round(total * 0.10))
        training_count = total - validation_count - testing_count
        validation_end = training_count + validation_count

        # Divide each class separately, without assigning an image twice.
        splits[label] = {
            'training': items[:training_count],
            'validation': items[training_count:validation_end],
            'testing': items[validation_end:]
        }

    return splits


def save_dataset(splits, counts):
    split_rows = []
    manifest = []
    seen = set()
    totals = [0, 0, 0, 0, 0]

    for label in CLASSES:
        groups = splits[label]
        training = len(groups['training'])
        validation = len(groups['validation'])
        testing = len(groups['testing'])
        numbers = [counts[label], training, validation, testing,
                   training + validation + testing]
        split_rows.append([label] + numbers)
        for i in range(len(numbers)):
            totals[i] += numbers[i]

        for split, items in groups.items():
            folder = DATASET / split / label
            folder.mkdir(parents=True)
            for index, (source, image) in enumerate(items, start=1):
                filename = f'{index:04d}_{Path(source).stem}.png'
                destination = folder / filename
                image.save(destination, compress_level=1)

                # Verify the saved image, not just the image in memory.
                with Image.open(destination) as saved:
                    if saved.mode != 'RGB' or saved.size != IMAGE_SIZE:
                        raise ValueError(f'Unexpected image format: {destination}')
                    fingerprint = pixel_hash(saved)

                if fingerprint in seen or fingerprint != pixel_hash(image):
                    raise ValueError(f'Duplicate or changed image: {destination}')
                seen.add(fingerprint)
                manifest.append([source, label, split,
                                 destination.relative_to(ROOT).as_posix(), fingerprint])

    split_rows.append(['TOTAL'] + totals)
    save_csv('split_counts.csv', ['class', 'original', 'training',
             'validation', 'testing', 'unique'], split_rows)
    save_csv('manifest.csv', ['source', 'class', 'split', 'output', 'pixel_sha256'], manifest)
    return split_rows


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError('Place archive.zip beside this script.')
    if DATASET.exists() or REPORTS.exists():
        raise FileExistsError('Move or rename the existing output folders first.')

    images, counts, duplicates, corrupt = read_images()
    total = 0
    for label in CLASSES:
        if len(images[label]) < 3:
            raise ValueError(f'Not enough images in {label}.')
        total += len(images[label])
    if total < 1000:
        raise ValueError('The dataset needs at least 1,000 usable images.')

    REPORTS.mkdir()
    save_csv('duplicates.csv', ['excluded', 'kept', 'reason'], duplicates)
    save_csv('corrupt_images.csv', ['file', 'error'], corrupt)
    splits = split_images(images)
    rows = save_dataset(splits, counts)

    print('Image size:', IMAGE_SIZE)
    print('Duplicates excluded:', len(duplicates))
    print('Corrupt images excluded:', len(corrupt))
    print('Class\tOriginal\tTraining\tValidation\tTesting\tUnique')
    for row in rows:
        print(*row, sep='\t')
    print('Exact duplicate check passed for all saved images.')


if __name__ == '__main__':
    main()
