"""Cross-platform mouse controller with native Hyprland (hyprctl) support."""

import json
import shutil
import subprocess


class MouseController:
    """Moves and clicks the OS cursor using hyprctl (Hyprland) or PyAutoGUI fallback."""

    def __init__(self) -> None:
        self._has_hyprctl = shutil.which("hyprctl") is not None
        self._has_ydotool = shutil.which("ydotool") is not None
        self._pg = None
        self.width, self.height = 1920, 1080

        if self._has_hyprctl:
            self._init_hyprland_size()
        else:
            try:
                import pyautogui as pg
                pg.FAILSAFE = False
                self.width, self.height = pg.size()
                self._pg = pg
            except Exception:
                pass

    def _init_hyprland_size(self) -> None:
        try:
            out = subprocess.check_output(["hyprctl", "monitors", "-j"], text=True, timeout=1.0)
            monitors = json.loads(out)
            if monitors:
                self.width = int(monitors[0].get("width", 1920))
                self.height = int(monitors[0].get("height", 1080))
        except Exception:
            pass

    def move_to(self, x: int, y: int) -> None:
        if self._has_ydotool:
            subprocess.Popen(
                ["ydotool", "mousemove", "--absolute", "-x", str(x), "-y", str(y)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._has_hyprctl:
            subprocess.Popen(
                ["hyprctl", "dispatch", "movecursor", str(x), str(y)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._pg is not None:
            self._pg.moveTo(x, y)

    def click(self) -> None:
        if self._has_ydotool:
            subprocess.Popen(
                ["ydotool", "click", "0xC0"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._pg is not None:
            self._pg.click()
