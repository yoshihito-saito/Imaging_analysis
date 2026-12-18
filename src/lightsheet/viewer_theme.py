"""Dark palette shared by the LifeCanvas controls and calibrated slice plots."""

import sys
from tkinter import TclError, ttk


BACKGROUND = "#181b20"
CONTROL = "#29313b"
FIELD = "#20262e"
TEXT = "#e5e9ee"
MUTED = "#b0bac5"
BORDER = "#485462"
ACTIVE = "#374453"
SELECTED = "#365a72"


def dark_window(window):
    window.configure(background=BACKGROUND)
    if sys.platform == "win32":
        import ctypes

        def title_bar():
            try:
                handle = int(str(window.tk.call("wm", "frame", window._w)), 0)
                enabled = ctypes.c_int(1)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(handle), 20, ctypes.byref(enabled), ctypes.sizeof(enabled))
            except (TclError, OSError):
                pass  # Window-manager decoration is optional.

        window.after_idle(title_bar)


def apply_theme(root):
    style = ttk.Style(root)
    name = "lightsheet-dark"
    if name not in style.theme_names():
        style.theme_create(name, parent="clam", settings={
            ".": {"configure": dict(background=BACKGROUND, foreground=TEXT, fieldbackground=FIELD,
                                    troughcolor=FIELD, selectbackground=SELECTED, selectforeground=TEXT,
                                    bordercolor=BORDER, lightcolor=CONTROL, darkcolor=CONTROL,
                                    arrowcolor=TEXT, focuscolor=MUTED, insertcolor=TEXT)},
            "TButton": {"configure": dict(background=CONTROL),
                        "map": {"background": [("pressed", SELECTED), ("active", ACTIVE)]}},
            "TCheckbutton": {"configure": dict(indicatorbackground=FIELD, indicatorforeground=TEXT),
                             "map": {"background": [("active", BACKGROUND)],
                                     "indicatorbackground": [("selected", SELECTED)]}},
            "TCombobox": {"configure": dict(background=CONTROL),
                          "map": {"fieldbackground": [("readonly", FIELD)],
                                  "foreground": [("readonly", TEXT)],
                                  "background": [("active", ACTIVE), ("readonly", CONTROL)]}},
            "TNotebook.Tab": {"configure": dict(background=CONTROL, padding=(10, 4)),
                              "map": {"background": [("selected", SELECTED), ("active", ACTIVE)]}},
            "Horizontal.TScale": {"configure": dict(background=BORDER, troughcolor=FIELD)},
        })
    style.theme_use(name)
    for option, value in (("background", FIELD), ("foreground", TEXT),
                          ("selectBackground", SELECTED), ("selectForeground", TEXT)):
        root.option_add(f"*TCombobox*Listbox.{option}", value)
    dark_window(root)


def dark_axes(ax):
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=MUTED)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
