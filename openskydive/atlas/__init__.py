"""Ground Chinese task plans on full-screen visual patch grids."""

from ..continuum import ROOT

OUT = ROOT / "artifacts" / "atlas"
NAMES = (
    "搜索",
    "主页",
    "收藏",
    "邮件",
    "日历",
    "相机",
    "播放",
    "下载",
    "云盘",
    "锁定",
    "喜欢",
    "回收站",
)
CODES = "ABCDEFGHIJKL"
RECALL = "X"
MEMORIZE = "M"
WIDTH, HEIGHT = 640, 384
__all__ = ["CODES", "HEIGHT", "MEMORIZE", "NAMES", "OUT", "RECALL", "ROOT", "WIDTH"]
