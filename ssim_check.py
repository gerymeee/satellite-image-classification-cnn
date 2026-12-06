import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'preprocessing_results'
INPUT = REPORTS / 'similar_images.csv'
OUTPUT = REPORTS / 'ssim_review'
HIGH_THRESHOLD = 0.98
REVIEW_THRESHOLD = 0.95
PAIRS_PER_PAGE = 8
MAX_PREVIEW_PAIRS = 40


def compare_images(first_path, second_path):
    # Compare the full processed RGB images, not smaller grayscale previews.
    with Image.open(first_path) as image:
        first = np.array(image.convert('RGB'))
    with Image.open(second_path) as image:
        second = np.array(image.convert('RGB'))

    if first.shape != second.shape:
        raise ValueError(f'Image sizes differ: {first_path} and {second_path}')

    return float(structural_similarity(first, second, channel_axis=2, data_range=255))


def review_priority(score):
    if score >= HIGH_THRESHOLD:
        return 'High'
    if score >= REVIEW_THRESHOLD:
        return 'Medium'
    return 'Low'


def read_and_score_pairs():
    results = []
    with INPUT.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        for row in reader:
            first_path = ROOT / row['image_1']
            second_path = ROOT / row['image_2']
            score = compare_images(first_path, second_path)
            row['ssim'] = score
            row['priority'] = review_priority(score)
            results.append(row)

    # Highest similarity scores appear first in the report.
    results.sort(key=lambda row: row['ssim'], reverse=True)
    for index, row in enumerate(results, start=1):
        row['rank'] = index
    return results


def save_results(results):
    columns = ['rank', 'image_1', 'split_1', 'image_2', 'split_2',
               'mean_pixel_difference', 'ssim', 'priority']
    with (OUTPUT / 'ranked_pairs.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def make_contact_sheets(results):
    # Preview the strongest matches first. All scores remain in the CSV.
    candidates = []
    for row in results:
        if row['ssim'] >= REVIEW_THRESHOLD:
            candidates.append(row)
    candidates = candidates[:MAX_PREVIEW_PAIRS]

    for start in range(0, len(candidates), PAIRS_PER_PAGE):
        page = candidates[start:start + PAIRS_PER_PAGE]
        height = 45 + math.ceil(len(page) / 2) * 260
        sheet = Image.new('RGB', (1120, height), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((18, 15), 'SSIM review - candidates only, not confirmed duplicates', fill='black')

        for index, row in enumerate(page):
            x = 18 + (index % 2) * 550
            y = 45 + (index // 2) * 260
            draw.text((x, y), f"Rank {row['rank']} | SSIM: {row['ssim']:.6f} | {row['priority']}", fill='black')

            for side in [1, 2]:
                path = Path(row[f'image_{side}'])
                with Image.open(ROOT / path) as saved:
                    image = saved.convert('RGB')
                    image = image.resize((192, 192), Image.Resampling.NEAREST)
                image_x = x + (side - 1) * 265
                sheet.paste(image, (image_x, y + 20))
                draw.text((image_x, y + 216), f"{row[f'split_{side}']} / {path.parent.name}", fill='black')
                draw.text((image_x, y + 232), path.name, fill='black')

        page_number = start // PAIRS_PER_PAGE + 1
        sheet.save(OUTPUT / f'contact_sheet_{page_number:02d}.png')

    return len(candidates)


def main():
    if not INPUT.is_file():
        raise FileNotFoundError('Run check_similar.py first to generate similar_images.csv.')
    if OUTPUT.exists():
        raise FileExistsError('Move or rename ssim_review before running again.')

    results = read_and_score_pairs()
    OUTPUT.mkdir()
    save_results(results)
    preview_count = make_contact_sheets(results)

    counts = {'High': 0, 'Medium': 0, 'Low': 0}
    for row in results:
        counts[row['priority']] += 1

    print('Total candidate pairs:', len(results))
    print(f'High priority (SSIM >= {HIGH_THRESHOLD}):', counts['High'])
    print(f'Medium priority ({REVIEW_THRESHOLD} <= SSIM < {HIGH_THRESHOLD}):', counts['Medium'])
    print(f'Low priority (SSIM < {REVIEW_THRESHOLD}):', counts['Low'])
    print('Pairs included in contact sheets:', preview_count)
    print('Results saved to:', OUTPUT)
    print('No images were deleted or moved. SSIM is a screening score, not proof of duplication.')


if __name__ == '__main__':
    main()
