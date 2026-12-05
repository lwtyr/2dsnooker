"""Show the calibrated synthetic table as a standalone capture target."""
import argparse
from pathlib import Path

from .dpi import initialize_dpi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--title", default="Snooker Vision Synthetic Target")
    args = parser.parse_args()
    initialize_dpi()
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QLabel
    app = QApplication([])
    label = QLabel()
    label.setWindowTitle(args.title)
    label.setWindowFlags(label.windowFlags() | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.WindowDoesNotAcceptFocus)
    label.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    pixmap = QPixmap(str(Path(__file__).with_name("examples") / "sample.png"))
    ratio = label.devicePixelRatioF()
    pixmap.setDevicePixelRatio(ratio)
    label.setPixmap(pixmap)
    label.setFixedSize(round(pixmap.width()/ratio), round(pixmap.height()/ratio))
    label.show()
    QTimer.singleShot(int(args.seconds*1000), app.quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
