## 管理项目目录
from pathlib import Path

def find_project_root() -> Path:
    """找到项目的根目录"""
    current_path = Path(__file__).resolve()
    for parent in current_path.parents:
        if (parent / 'src').exists() and (parent / "scripts").exists():
            return parent
    raise FileNotFoundError("未找到项目根目录，请确保包含 'src' 和 'scripts' 文件夹。")


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / 'data'
SIM_FIELD_DATA_DIR = DATA_DIR / 'sim_field_data'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
CONFIGS_DIR = PROJECT_ROOT / 'configs'
