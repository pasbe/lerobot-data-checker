# LeRobot Dataset Validator

A lightweight validation tool for checking the integrity and quality of LeRobot datasets before preprocessing or finetuning.

## Features

The validator performs the following checks

- Validates dataset structure (images, states, actions, language fields)
- Verifies metadata such as FPS and episode lengths
- Detects missing keys, NaN, and infinite values
- Computes state and action ranges
- Detects extreme frame-to-frame action jumps
- Checks timestamp consistency and frame drops
- Identifies duplicate image frames using perceptual hashing
- Reports empty language instructions for VLA datasets

After validation, a summary is printed to the console and a detailed `report.json` is generated.

## Usage

Validate an entire dataset

```bash
python validate_lerobot_dataset.py lerobot/droid_1.0.1
```

Validate selected episodes

```bash
python validate_lerobot_dataset.py lerobot/droid_1.0.1 --episodes 0 1 2
```

Increase the number of sampled frames

```bash
python validate_lerobot_dataset.py lerobot/droid_1.0.1 --samples 500
```

## Output

The validator reports

- Dataset information
- Episode statistics
- Image resolutions
- State and action statistics
- Temporal consistency
- Duplicate frames
- Missing or invalid values
- Warnings and critical issues

A dataset is considered valid if no critical issues are detected.

## Output Files

| File | Description |
|------|-------------|
| `report.json` | Complete validation report in JSON format |