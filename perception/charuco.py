"""The calibration sheet: a ChArUco board, 8 x 6 squares, OpenCV's 4x4_50 marker dictionary.

The printable sheets are calibration/so101-charuco-letter.pdf and -a4.pdf; print at 100%, and the squares
measure about 29 mm. calibration/so101-charuco-screen.png is the same board to show full-screen on a phone or
tablet. Measure one and give the size in mm to whatever uses the sheet: a printer that
shrinks the page by a few percent is common.
"""
import cv2

COLS, ROWS = 8, 6
BOARD_ID = "so101-charuco-8x6-4x4_50-v1"
MARKER_SHARE = .72      # marker side over square side


def board():
    """The board in square units (square = 1.0)."""
    return cv2.aruco.CharucoBoard((COLS, ROWS), 1.0, MARKER_SHARE,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
