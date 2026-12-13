"""TFDS UC Merced loader; fixed class-wise manifest and leakage audits.

Rows use stable TFDS 'train' enumeration indices with shuffle_files=False; a SHA256
of source RGB bytes is verified on every reload so a TFDS change fails loudly.
"""
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations

import numpy as np
from .config import (ASSIGNED_LABEL_IDS, DATASET_ID, DATA_DIR, IMG_SIZE,
                     SAMPLES_PER_CLASS, SEED, BATCH_SIZE, ensure_dirs)
from .reproducibility import json_write


def source_sha256(image):
    image = np.asarray(image)
    return hashlib.sha256(image.tobytes()).hexdigest()


def difference_hash(image):
    """64-bit perceptual difference hash (candidate detector, NOT a duplicate proof)."""
    import tensorflow as tf
    x = tf.image.rgb_to_grayscale(tf.convert_to_tensor(image))
    x = tf.image.resize(tf.cast(x, tf.float32), [8, 9], antialias=True).numpy()[..., 0]
    bits = (x[:, 1:] > x[:, :-1]).reshape(-1)
    return int(''.join('1' if bit else '0' for bit in bits), 2)


def read_source():
    import tensorflow_datasets as tfds
    ds, info = tfds.load(DATASET_ID, split='train', as_supervised=True,
                         with_info=True, shuffle_files=False)
    names = {str(original): info.features['label'].int2str(original)
             for original in ASSIGNED_LABEL_IDS}
    print('Authoritative label mapping:', names)
    return ds, info, names


def _select_manifest_rows(ds, names):
    import tensorflow_datasets as tfds
    from .config import ASSIGNED_LABEL_IDS
    per_label = {label: [] for label in ASSIGNED_LABEL_IDS}
    sha_seen = {}
    source_total = 0
    source_bytes = 0
    exact_dups = []
    for index, (im, lab) in enumerate(tfds.as_numpy(ds)):
        original_label = int(lab)
        if original_label not in per_label:
            continue
        if im.ndim != 3 or im.shape[2] != 3 or any(n <= 0 for n in im.shape):
            raise ValueError(f'Invalid image shape at TFDS index {index}: {im.shape}')
        source_total += 1
        source_bytes += im.nbytes
        sha = source_sha256(im)
        if sha in sha_seen:
            exact_dups.append((index, sha_seen[sha]))
            continue
        sha_seen[sha] = index
        per_label[original_label].append({
            'index': index, 'original_label': original_label,
            'label': ASSIGNED_LABEL_IDS.index(original_label),
            'class_name': names[str(original_label)], 'sha256': sha,
            'height': int(im.shape[0]), 'width': int(im.shape[1]),
            'source_bytes': int(im.nbytes),
        })
    if exact_dups:
        print('Excluded exact duplicate sources:', exact_dups[:10], f'(count={len(exact_dups)})')
    need = sum(SAMPLES_PER_CLASS.values())
    rng = np.random.default_rng(SEED)
    rows = []
    for original_label in ASSIGNED_LABEL_IDS:
        candidates = per_label[original_label]
        if len(candidates) < need:
            raise RuntimeError(f'Class {original_label} has only {len(candidates)} unique images; '
                               f'need {need}. Instructor approval required to change quotas.')
        selected = rng.permutation(len(candidates))[:need]
        offset = 0
        for split, amount in SAMPLES_PER_CLASS.items():
            for idx in selected[offset:offset + amount]:
                rows.append({**candidates[int(idx)], 'split': split})
            offset += amount
    rows.sort(key=lambda row: row['index'])
    return rows, {'eligible_source_images': source_total,
                  'eligible_source_bytes': source_bytes,
                  'duplicate_sources_excluded': len(exact_dups)}


def _write_manifest(rows):
    with (DATA_DIR / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows():
    path = DATA_DIR / 'split_manifest.csv'
    if not path.exists():
        raise FileNotFoundError('Run: python run_experiment.py --stage data')
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    for r in rows:
        for col in ('index', 'original_label', 'label', 'height', 'width', 'source_bytes'):
            r[col] = int(r[col])
    validate_manifest(rows)
    return rows


def validate_manifest(rows):
    if len(rows) != 500:
        raise ValueError(f'Expected 500 manifest entries, got {len(rows)}')
    if len({r['index'] for r in rows}) != 500 or len({r['sha256'] for r in rows}) != 500:
        raise ValueError('Manifest has duplicate source IDs or image hashes')
    for label in range(5):
        for split, count in SAMPLES_PER_CLASS.items():
            actual = sum(r['label'] == label and r['split'] == split for r in rows)
            if actual != count:
                raise ValueError(f'Split {split} class {label}: expected {count}, found {actual}')
        for r in rows:
            if r['label'] == label and r['original_label'] != ASSIGNED_LABEL_IDS[label]:
                raise ValueError(f'Manifest mapping inconsistency: {r}')


def load_images_from_manifest(rows, ds):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    selected = {r['index']: r for r in rows}
    image_by_index = {}
    dhashes = {}
    for index, (image, lab) in enumerate(tfds.as_numpy(ds)):
        row = selected.get(index)
        if row is None:
            continue
        if int(lab) != row['original_label'] or source_sha256(image) != row['sha256']:
            raise RuntimeError(f'TFDS dataset version/order or image bytes changed at index {index}; '
                               'regenerate manifest and rerun all models.')
        resized = tf.image.resize(tf.cast(image, tf.float32), IMG_SIZE,
                                  method='bilinear', antialias=True).numpy()
        image_by_index[index] = resized
        dhashes[index] = difference_hash(image)
        if len(image_by_index) == len(rows):
            break
    if len(image_by_index) != len(rows):
        raise RuntimeError('Some manifest IDs not present in TFDS source')
    return image_by_index, dhashes


def audit_near_duplicates(rows, dhashes, threshold=5):
    """Flag suspicious pairs *across splits* for human visual inspection."""
    candidates = []
    for a, b in combinations(rows, 2):
        if a['split'] == b['split']:
            continue
        distance = (dhashes[a['index']] ^ dhashes[b['index']]).bit_count()
        if distance <= threshold:
            candidates.append((a['index'], b['index'], a['split'], b['split'],
                               a['class_name'], b['class_name'], distance))
    with (DATA_DIR / 'near_duplicate_candidates.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['index_a', 'index_b', 'split_a', 'split_b',
                         'class_a', 'class_b', 'dhash_hamming_distance'])
        writer.writerows(candidates)
    return candidates


def create_near_duplicate_contact_sheets(candidates, images_by_index, max_sheets=40):
    """Make human-reviewable paired image grids; candidates are NOT automatically removed."""
    from PIL import Image, ImageDraw
    if not candidates:
        return 0
    per_sheet = 12
    count = 0
    for start in range(0, len(candidates), per_sheet):
        if count >= max_sheets:
            print(f'WARNING: only first {max_sheets * per_sheet} candidate pairs visualized; '
                  'review remaining IDs using the CSV and TFDS manually.')
            break
        pairs = candidates[start:start + per_sheet]
        canvas = Image.new('RGB', (580, len(pairs) * 136), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, (ia, ib, split_a, split_b, class_a, class_b, distance) in enumerate(pairs):
            ya = row * 136
            image_a = Image.fromarray(np.clip(images_by_index[ia], 0, 255).astype('uint8'))
            image_b = Image.fromarray(np.clip(images_by_index[ib], 0, 255).astype('uint8'))
            canvas.paste(image_a.resize((120, 120)), (10, ya + 7))
            canvas.paste(image_b.resize((120, 120)), (150, ya + 7))
            draw.text((285, ya + 15), f'IDs {ia} / {ib} | dhash distance {distance}', fill='black')
            draw.text((285, ya + 40), f'{split_a}: {class_a}', fill='black')
            draw.text((285, ya + 65), f'{split_b}: {class_b}', fill='black')
            draw.text((285, ya + 90), 'Inspect visually before submission.', fill='black')
        canvas.save(DATA_DIR / f'near_duplicate_contact_sheet_{count + 1:02}.png')
        count += 1
    return count


def prepare_data(force=False):
    ensure_dirs()
    ds, info, names = read_source()
    manifest_path = DATA_DIR / 'split_manifest.csv'
    if manifest_path.exists() and not force:
        rows = manifest_rows()
        summary = json.loads((DATA_DIR / 'dataset_summary.json').read_text(encoding='utf-8'))
        print('Reusing locked split_manifest.csv (use --force-data ONLY before training).')
    else:
        rows, summary = _select_manifest_rows(ds, names)
        validate_manifest(rows)
        _write_manifest(rows)
    images, dhashes = load_images_from_manifest(rows, ds)
    near = audit_near_duplicates(rows, dhashes)
    contact_sheet_count = create_near_duplicate_contact_sheets(near, images)
    if near:
        print(f'WARNING: {len(near)} cross-split near-duplicate candidate pairs to review: '
              'data/near_duplicate_candidates.csv. The heuristic does not establish duplicates.')
    summary.update({
        'dataset': DATASET_ID, 'source_split': 'train', 'team_seed': SEED,
        'original_label_mapping': names, 'image_size': [*IMG_SIZE, 3],
        'selected_image_bytes_original': sum(r['source_bytes'] for r in rows),
        'resized_float32_bytes': 500 * IMG_SIZE[0] * IMG_SIZE[1] * 3 * 4,
        'selected_class_counts': dict(Counter(r['original_label'] for r in rows)),
        'split_counts': dict(Counter(r['split'] for r in rows)),
        'near_duplicate_candidates': len(near),
        'near_duplicate_contact_sheets': contact_sheet_count,
        'manual_near_duplicate_audit_required': bool(near),
        'tfds_version': str(info.version),
        'tfds_citation': info.citation,
        'tfds_homepage': info.homepage,
        'license_note': 'Review dataset terms and cite original dataset paper; TFDS may not supply a license field.',
    })
    json_write(DATA_DIR / 'dataset_summary.json', summary)
    json_write(DATA_DIR / 'class_names.json', [names[str(i)] for i in ASSIGNED_LABEL_IDS])
    for split in SAMPLES_PER_CLASS:
        these = [r for r in rows if r['split'] == split]
        x = np.stack([images[r['index']] for r in these]).astype('float32')
        y = np.array([r['label'] for r in these], dtype=np.int32)
        np.savez_compressed(DATA_DIR / f'{split}.npz', images=x, labels=y,
                            source_indices=np.array([r['index'] for r in these]))
    print('Balanced fixed manifest:', summary['split_counts'])
    return summary


def read_arrays():
    result = {}
    for split in ('train', 'val', 'test'):
        path = DATA_DIR / f'{split}.npz'
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}; run: python run_experiment.py --stage data')
        with np.load(path) as a:
            result[split] = (a['images'], a['labels'], a['source_indices'])
    return result


def tf_datasets():
    import tensorflow as tf
    arrays = read_arrays()
    result = {}
    for split in ('train', 'val'):
        x, y, _ = arrays[split]
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if split == 'train':
            ds = ds.shuffle(len(y), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        options = tf.data.Options()
        options.experimental_deterministic = True
        result[split] = ds.with_options(options)
    return result
