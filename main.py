# -*- coding: utf-8 -*-
"""Điểm khởi chạy chương trình Tách và nhận biết màu đối tượng trong không gian HSV."""

import tkinter as tk
from ui.app import HSVSegmentationApp


def main() -> None:
    root = tk.Tk()
    HSVSegmentationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
