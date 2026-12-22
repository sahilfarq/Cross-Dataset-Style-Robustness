from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "generated"

DEFAULT_SEED = 4107
INPUT_IMAGE_SIZE = 96
CORRUPTION_SEVERITIES = (0.2, 0.4, 0.6, 0.8)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

GTSRB_CLASS_NAMES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve left",
    "Dangerous curve right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 tons",
]

EUROSAT_CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    num_classes: int
    input_size: int
    class_names: tuple[str, ...]
    split_strategy: str
    train_fraction: float
    val_fraction: float
    test_fraction: float
    fake_train_pool_size: int
    fake_test_size: int | None = None


DATASET_SPECS = {
    "gtsrb": DatasetSpec(
        name="gtsrb",
        display_name="GTSRB",
        num_classes=43,
        input_size=INPUT_IMAGE_SIZE,
        class_names=tuple(GTSRB_CLASS_NAMES),
        split_strategy="official_test",
        train_fraction=0.9,
        val_fraction=0.1,
        test_fraction=0.0,
        fake_train_pool_size=860,
        fake_test_size=215,
    ),
    "eurosat": DatasetSpec(
        name="eurosat",
        display_name="EuroSAT",
        num_classes=10,
        input_size=INPUT_IMAGE_SIZE,
        class_names=tuple(EUROSAT_CLASS_NAMES),
        split_strategy="random_split",
        train_fraction=0.7,
        val_fraction=0.1,
        test_fraction=0.2,
        fake_train_pool_size=1000,
    ),
}


@dataclass(frozen=True)
class ModelDefaults:
    model_name: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    pretrained: bool = False


MODEL_DEFAULTS = {
    "small_cnn": ModelDefaults(
        model_name="small_cnn",
        epochs=12,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=1e-4,
    ),
    "deep_cnn": ModelDefaults(
        model_name="deep_cnn",
        epochs=18,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=1e-4,
    ),
    "resnet18": ModelDefaults(
        model_name="resnet18",
        epochs=12,
        batch_size=32,
        learning_rate=3e-4,
        weight_decay=1e-4,
        pretrained=True,
    ),
}


@dataclass(frozen=True)
class TrainingConfig:
    dataset_name: str
    num_classes: int
    input_size: int
    class_names: tuple[str, ...]
    model_name: str
    regime: str
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    pretrained: bool
    seed: int
    device: str
    data_dir: Path
    checkpoint_dir: Path
    output_dir: Path
    run_name: str
    checkpoint_name: str
    num_workers: int = 0
    early_stopping_patience: int | None = None
    min_epochs: int = 0
    train_limit: int | None = None
    val_limit: int | None = None
    test_limit: int | None = None
    use_fake_data: bool = False
    download: bool = True
    severity_min: float = 0.0
    severity_max: float = 0.8
    augmentation_mode: str = "clean"
    run_tag: str | None = None

    def to_dict(self) -> dict[str, object]:
        config = asdict(self)
        config["data_dir"] = str(self.data_dir)
        config["checkpoint_dir"] = str(self.checkpoint_dir)
        config["output_dir"] = str(self.output_dir)
        config["class_names"] = list(self.class_names)
        return config


def build_run_name(
    dataset_name: str,
    model_name: str,
    regime: str,
    seed: int,
    *,
    augmentation_mode: str,
    run_tag: str | None,
) -> str:
    parts = [dataset_name, model_name, regime]
    if run_tag:
        parts.append(run_tag)
    if regime == "randomized" and augmentation_mode not in {"clean", "full"}:
        parts.append(augmentation_mode)
    parts.append(f"seed{seed}")
    return "_".join(parts)


def build_training_config(
    dataset_name: str,
    model_name: str,
    regime: str,
    *,
    batch_size: int | None = None,
    epochs: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    pretrained: bool | None = None,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    data_dir: Path = DATA_DIR,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    output_dir: Path = RESULTS_DIR,
    num_workers: int = 0,
    early_stopping_patience: int | None = None,
    min_epochs: int = 0,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
    use_fake_data: bool = False,
    download: bool = True,
    severity_min: float = 0.0,
    severity_max: float = 0.8,
    augmentation_mode: str = "clean",
    run_tag: str | None = None,
) -> TrainingConfig:
    dataset_spec = DATASET_SPECS[dataset_name]
    model_defaults = MODEL_DEFAULTS[model_name]
    resolved_augmentation_mode = "clean" if regime == "clean" else augmentation_mode
    if regime == "randomized" and resolved_augmentation_mode == "clean":
        resolved_augmentation_mode = "full"
    resolved_pretrained = model_defaults.pretrained if pretrained is None else pretrained
    if use_fake_data and model_name == "resnet18":
        resolved_pretrained = False

    run_name = build_run_name(
        dataset_name,
        model_name,
        regime,
        seed,
        augmentation_mode=resolved_augmentation_mode,
        run_tag=run_tag,
    )
    checkpoint_name = f"{run_name}_best.pt"
    return TrainingConfig(
        dataset_name=dataset_name,
        num_classes=dataset_spec.num_classes,
        input_size=dataset_spec.input_size,
        class_names=dataset_spec.class_names,
        model_name=model_name,
        regime=regime,
        batch_size=batch_size or model_defaults.batch_size,
        epochs=epochs or model_defaults.epochs,
        learning_rate=learning_rate or model_defaults.learning_rate,
        weight_decay=model_defaults.weight_decay if weight_decay is None else weight_decay,
        pretrained=resolved_pretrained,
        seed=seed,
        device=device,
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        run_name=run_name,
        checkpoint_name=checkpoint_name,
        num_workers=num_workers,
        early_stopping_patience=early_stopping_patience,
        min_epochs=min_epochs,
        train_limit=train_limit,
        val_limit=val_limit,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
        severity_min=severity_min,
        severity_max=severity_max,
        augmentation_mode=resolved_augmentation_mode,
        run_tag=run_tag,
    )
