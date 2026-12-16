"""Prepare a blank, shot-level human-label sheet for frontal footage."""
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INVENTORY = ROOT.parent / '素材检查/front_videos.csv'
SOURCE = ROOT.parent / '台球正面视频'
OUTPUT = ROOT / 'evaluation/labels_template.csv'
VIDEO_TYPES = {'.mp4', '.mov', '.m4v', '.avi', '.mkv'}
FIELDS = (
    'video', 'shot_id', 'player_id', 'rater_id', 'camera_setup_id',
    'clip_usable', 'unusable_reason', 'contact_last_static_frame',
    'shaft_reference_frame', 'shaft_x1_px', 'shaft_y1_px', 'shaft_x2_px', 'shaft_y2_px',
    'stroke_straightness_score_0_5', 'chin_alignment_score_0_5', 'confidence_1_5', 'notes',
)


def discover_videos(inventory=INVENTORY, source=SOURCE):
    if inventory.is_file():
        with inventory.open(encoding='utf-8-sig', newline='') as file:
            names = {row['file'] for row in csv.DictReader(file)}
    else:
        names = {path.relative_to(source).as_posix() for path in source.rglob('*')
                 if path.is_file() and path.suffix.lower() in VIDEO_TYPES}
    return sorted(names, key=lambda name: (name.casefold(), name))


def write_template(output=OUTPUT, names=None):
    names = discover_videos() if names is None else list(names)
    if not names:
        raise ValueError('未找到可标注的视频素材。')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        # One starter row per clip. Review and duplicate for every additional shot/rater.
        writer.writerows({'video': name, 'shot_id': '1'} for name in names)
    return len(names)


def main():
    count = write_template()
    print(f'已建立 {count} 条素材标注起始行：{OUTPUT}')
    print('每行是一位评审对一杆球的标注；多杆或多位评审请复制对应行。评分字段保持空白。')


if __name__ == '__main__':
    main()
