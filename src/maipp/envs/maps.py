from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any
import json
import numpy as np


# =========================================================
# 1. 环境运行时真正需要的地图状态
# =========================================================
@dataclass
class MapState:
    """
    当前地图在环境运行时需要的一组状态
    """
    field: np.ndarray
    gp_hyperparams: dict
    gp_lengthscale: float
    gp_outputscale: float
    gp_noise: float
    gp_mode: Optional[str]
    conc_min: float
    conc_max: float
    sigma_f: float
    prior_var: float


@dataclass
class DatasetMapItem:
    """
    数据集中的单张地图条目
    """
    split: str                  # train / eval / test
    num_sources: int            # sources_3 -> 3
    map_id: str                 # map_000
    map_dir: Path               # 对应目录
    field_path: Path            # field_final.npz
    config_path: Optional[Path] # config.json，可为空
    meta_path: Optional[Path]   # meta.json，可为空
    field: Optional[np.ndarray] = None   # preload=True 时预加载


# =========================================================
# 2. 基础工具：单图加载
# =========================================================
def load_single_field(field_path: str | Path, grid_size: tuple[int, int]) -> np.ndarray:
    """
    加载单张 field_final.npz，并检查形状
    """
    field_path = Path(field_path)
    data = np.load(field_path)
    field = data["z"]

    if field.shape != grid_size:
        raise ValueError(f"Field shape {field.shape} != expected grid_size {grid_size}")

    return field.astype(np.float32)


# =========================================================
# 3. 扫描新的数据集目录结构
# =========================================================
def scan_split_maps(
    dataset_root: str | Path,
    split: str,
    grid_size: tuple[int, int],
    preload_fields: bool = True,
    allowed_source_counts: Optional[list[int]] = None,
) -> list[DatasetMapItem]:
    """
    扫描一个 split 下的所有地图。

    目录结构示例：
        dataset_root/train/sources_3/map_000/field_final.npz
        dataset_root/eval/sources_4/map_002/field_final.npz
    """
    dataset_root = Path(dataset_root)
    split_dir = dataset_root / split

    if not split_dir.exists():
        raise FileNotFoundError(f"split directory not found: {split_dir}")

    items: list[DatasetMapItem] = []

    for source_dir in sorted(split_dir.glob("sources_*")):
        if not source_dir.is_dir():
            continue

        try:
            num_sources = int(source_dir.name.split("_")[1])
        except Exception:
            print(f"[Warn] 跳过无法解析的 source 目录: {source_dir}")
            continue

        if allowed_source_counts is not None and num_sources not in allowed_source_counts:
            continue

        for map_dir in sorted(source_dir.glob("map_*")):
            if not map_dir.is_dir():
                continue

            field_path = map_dir / "field_final.npz"
            config_path = map_dir / "config.json"
            meta_path = map_dir / "meta.json"

            if not field_path.exists():
                print(f"[Warn] 缺少 field_final.npz，跳过: {map_dir}")
                continue

            item = DatasetMapItem(
                split=split,
                num_sources=num_sources,
                map_id=map_dir.name,
                map_dir=map_dir,
                field_path=field_path,
                config_path=config_path if config_path.exists() else None,
                meta_path=meta_path if meta_path.exists() else None,
                field=load_single_field(field_path, grid_size) if preload_fields else None,
            )
            items.append(item)

    if len(items) == 0:
        raise ValueError(f"split={split} 下没有成功加载任何地图，请检查目录结构: {split_dir}")

    print(f"[MapDataset] split={split} loaded {len(items)} maps")
    return items


def sample_map_item(
    items: list[DatasetMapItem],
    np_random: np.random.RandomState,
    random_select: bool,
    fixed_index: int = 0,
) -> DatasetMapItem:
    """
    从一个 split 的地图列表中选一张图：
    - random_select=True  -> 随机取
    - random_select=False -> 固定 index
    """
    if len(items) == 0:
        raise ValueError("地图列表为空，无法采样")

    if random_select:
        idx = int(np_random.randint(len(items)))
    else:
        idx = int(np.clip(fixed_index, 0, len(items) - 1))

    return items[idx]


# =========================================================
# 4. 从 field + config 构造环境真正使用的 map_state
# =========================================================
def build_map_state(
    raw_field: np.ndarray,
    config_path: str | Path | None,
    gp_lengthscale_factor: float,
    gp_grid_N: int,
) -> MapState:
    """
    从原始 field + config.json 构造环境真正使用的地图状态
    包括：
    - 归一化后的 field
    - GP 超参数
    - prior_var
    """
    field = raw_field.astype(np.float32).copy()

    conc_min = 0.0
    conc_max = None
    gp_hyperparams: dict[str, Any] = {}
    gp_lengthscale = float("nan")
    gp_outputscale = float("nan")
    gp_noise = float("nan")
    gp_mode = None
    sigma_f = 1.0

    if config_path is not None:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)

            gp_hyperparams = dict(config.get("gp_hyperparams", {}))
            gp_lengthscale = float(gp_hyperparams.get("lengthscale", np.nan)) * gp_lengthscale_factor
            gp_outputscale = float(gp_hyperparams.get("outputscale", np.nan))
            gp_noise = float(gp_hyperparams.get("noise", np.nan))
            gp_mode = gp_hyperparams.get("mode", None)

            # 将放缩后的 lengthscale 写回，便于环境统一读取
            gp_hyperparams["lengthscale"] = gp_lengthscale

            # 优先从 sources 中提取 amp 最大值作为浓度上界
            sources = config.get("sources", None)
            if isinstance(sources, list):
                amps = []
                for s in sources:
                    try:
                        amp = float(s.get("amp", np.nan))
                        if not np.isnan(amp):
                            amps.append(amp)
                    except Exception:
                        continue
                if amps:
                    conc_max = float(max(amps))

            if not np.isnan(gp_outputscale):
                sigma_f = gp_outputscale

        except Exception as e:
            print(f"[Warn] 加载配置失败: {e}，改用默认参数")
            gp_hyperparams = {}
            sigma_f = 1.0

    if conc_max is None:
        conc_max = float(np.max(field)) if field.size > 0 else 1.0

    denom = conc_max - conc_min
    if abs(denom) < 1e-12:
        denom = 1.0

    field = (field - conc_min) / denom
    prior_var = gp_grid_N * gp_grid_N * sigma_f

    return MapState(
        field=field,
        gp_hyperparams=gp_hyperparams,
        gp_lengthscale=gp_lengthscale,
        gp_outputscale=gp_outputscale,
        gp_noise=gp_noise,
        gp_mode=gp_mode,
        conc_min=conc_min,
        conc_max=conc_max,
        sigma_f=sigma_f,
        prior_var=prior_var,
    )
