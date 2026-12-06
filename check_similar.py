import csv
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset'
REPORTS = ROOT / 'preprocessing_results'


def difference_hash(image):
    # Compare neighboring grayscale pixels to create a 64-bit visual fingerprint.
    small = image.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
    bits = ''
    for y in range(8):
        for x in range(8):
            left = small.getpixel((x, y))
            right = small.getpixel((x + 1, y))
            if left > right:
                bits += '1'
            else:
                bits += '0'
    return int(bits, 2)


def main():
    if not DATASET.is_dir() or not REPORTS.is_dir():
        raise FileNotFoundError('Run the preprocessing script first.')

    records = []
    for path in sorted(DATASET.glob('*/*/*.png')):
        with Image.open(path) as saved:
            image = saved.convert('RGB')
            # Use small previews for similarity screening, not for CNN training.
            preview = image.resize((64, 64), Image.Resampling.LANCZOS)
        split = path.parent.parent.name
        fingerprint = difference_hash(preview)
        records.append((path.relative_to(ROOT).as_posix(), split, preview, fingerprint))

    count = 0
    with open(REPORTS / 'similar_images.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['image_1', 'split_1', 'image_2', 'split_2', 'mean_pixel_difference'])
        for i in range(len(records)):
            name, split, image, fingerprint = records[i]
            for j in range(i):
                other_name, other_split, other_image, other_hash = records[j]
                if split == other_split:
                    continue
                # XOR marks different hash bits; bit_count counts them.
                distance = (fingerprint ^ other_hash).bit_count()
                if distance > 4:
                    continue
                difference = ImageChops.difference(image, other_image)
                channel_errors = ImageStat.Stat(difference).mean
                mean_error = sum(channel_errors) / 3
                if mean_error <= 1.0:
                    writer.writerow([name, split, other_name, other_split, round(mean_error, 4)])
                    count += 1

    print('Potentially similar cross-split pairs:', count)
    print('These are candidates for review, not confirmed duplicates.')


if __name__ == '__main__':
    main()
