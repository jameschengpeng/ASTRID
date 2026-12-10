"""The window's look: a cool gray page, white panels with thin edges and rounded corners, one deep blue accent,
page tabs shaped as pills that turn dark when chosen, small colored status pills, and IBM Plex type (Sans for text,
Sans Condensed for headings and labels, Mono for messages). The Plex files ship in ``fonts/`` under the SIL Open
Font License and are loaded for this program only; nothing is installed on the computer.

It is a ttk theme of its own ("astrid", built on "clam"), the same on Windows and macOS with Tk 8.6 or 9. The
rounded shapes are small images drawn here with Pillow (which matplotlib brings), at the screen's scale."""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any

BG = "#ECEFF4"              # the page behind the panels
SURFACE = "#FFFFFF"         # panels
SURFACE2 = "#F4F6FA"        # fields
CODE_BG = "#F7F9FC"         # the messages
INK = "#131A2A"
MUTED = "#586379"
FAINT = "#A3ABB9"           # text that cannot be used now
LINE = "#D4DAE4"
LINE_STRONG = "#B6C0CF"
EDGE = "#8A95A8"
ACCENT = "#2B45CF"
ACCENT_HOVER = "#2339B6"
ACCENT_PRESSED = "#1C2E94"
ACCENT_SOFT = "#E1E6FC"
ACCENT_OFF = "#A9B4EC"
OK = "#16764A"
OK_SOFT = "#DCF2E5"
HOLD = "#9E3179"
HOLD_SOFT = "#F7E2F0"
STOP = "#C0263C"
STOP_SOFT = "#FBE3E6"

FONT_DIR = Path(__file__).with_name("fonts")
STATUS = {"ready": (MUTED, SURFACE2, LINE), "busy": (ACCENT, ACCENT_SOFT, None), "done": (OK, OK_SOFT, None),
          "error": (STOP, STOP_SOFT, None), "stopped": (HOLD, HOLD_SOFT, None)}
_loaded: list[bool] = []


# --------------------------------------------------------------------------------------------- fonts
def load_fonts() -> bool:
    """The bundled IBM Plex files, for this process only (once). True when the system took them."""
    if _loaded:
        return _loaded[0]
    files = sorted(FONT_DIR.glob("*.ttf"))
    ok = False
    try:
        if files and sys.platform == "win32":
            import ctypes
            add = ctypes.windll.gdi32.AddFontResourceExW
            ok = sum(add(str(f), 0x10, 0) for f in files) > 0          # FR_PRIVATE: this process only
        elif files and sys.platform == "darwin":
            ok = _coretext(files)
        elif files:
            ok = _fontconfig(files)
    except Exception:  # noqa: BLE001 - the system's own fonts stand in
        ok = False
    _loaded.append(ok)
    return ok


def _coretext(files: list[Path]) -> bool:
    import ctypes
    import ctypes.util
    cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation") or "CoreFoundation")
    ct = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreText") or "CoreText")
    cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
    cf.CFURLCreateFromFileSystemRepresentation.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long,
                                                           ctypes.c_bool]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    ct.CTFontManagerRegisterFontsForURL.restype = ctypes.c_bool
    ct.CTFontManagerRegisterFontsForURL.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    ok = False
    for f in files:
        raw = os.fsencode(f)
        url = cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), False)
        if url:
            ok = bool(ct.CTFontManagerRegisterFontsForURL(url, 1, None)) or ok     # kCTFontManagerScopeProcess
            cf.CFRelease(url)
    return ok


def _fontconfig(files: list[Path]) -> bool:
    import ctypes
    import ctypes.util
    name = ctypes.util.find_library("fontconfig")
    if not name:
        return False
    fc = ctypes.cdll.LoadLibrary(name)
    fc.FcConfigAppFontAddFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    return any([bool(fc.FcConfigAppFontAddFile(None, os.fsencode(f))) for f in files])


def _pick(root: tk.Misc, candidates: list[tuple[str, str]], size: int) -> tuple[str, str]:
    """The first (family, weight) Tk really has; Windows names a heavier Plex face as its own family (SmBld)."""
    for family, weight in candidates:
        actual = str(tkfont.Font(root, family=family, size=size, weight=weight).actual("family"))
        if actual.lower() == family.lower():
            return family, weight
    return candidates[-1]


def _fonts(root: tk.Tk) -> None:
    """Tk's named fonts in IBM Plex Sans, and the theme's own: AstridTitle, AstridHeading, AstridLabel (the small
    capitals of field names), AstridMedium (buttons, tabs), AstridStrong, AstridSmall and AstridMono."""
    system = str(tkfont.nametofont("TkDefaultFont", root).actual("family"))
    mono_system = str(tkfont.nametofont("TkFixedFont", root).actual("family"))
    mac = sys.platform == "darwin"
    size = {"body": 13, "small": 11, "label": 10, "heading": 15, "title": 24, "mono": 12} if mac else \
        {"body": 10, "small": 9, "label": 8, "heading": 12, "title": 19, "mono": 9}
    sans = [("IBM Plex Sans", "normal"), (system, "normal")]
    medium = [("IBM Plex Sans Medm", "normal"), ("IBM Plex Sans Medium", "normal"), *sans]
    strong = [("IBM Plex Sans SmBld", "normal"), ("IBM Plex Sans SemiBold", "normal"), ("IBM Plex Sans", "bold"),
              (system, "bold")]
    cond = [("IBM Plex Sans Cond SmBld", "normal"), ("IBM Plex Sans Condensed SemiBold", "normal"),
            ("IBM Plex Sans Condensed", "bold"), ("IBM Plex Sans Cond", "bold"), (system, "bold")]
    cond_bold = [("IBM Plex Sans Cond", "bold"), ("IBM Plex Sans Condensed", "bold"), (system, "bold")]
    mono = [("IBM Plex Mono", "normal"), (mono_system, "normal")]
    body = _pick(root, sans, size["body"])
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"):
        tkfont.nametofont(name, root).configure(family=body[0], size=size["body"], weight=body[1])
    m = _pick(root, mono, size["mono"])
    tkfont.nametofont("TkFixedFont", root).configure(family=m[0], size=size["mono"])
    specs = {"AstridTitle": (cond_bold, size["title"]), "AstridHeading": (cond, size["heading"]),
             "AstridLabel": (cond, size["label"]), "AstridMedium": (medium, size["body"]),
             "AstridStrong": (strong, size["body"]), "AstridSmall": (sans, size["small"]),
             "AstridMono": (mono, size["mono"])}
    keep = []
    for name, (cands, sz) in specs.items():
        family, weight = _pick(root, cands, sz)
        try:
            tkfont.nametofont(name, root).configure(family=family, size=sz, weight=weight)
        except tk.TclError:
            keep.append(tkfont.Font(root, name=name, family=family, size=sz, weight=weight))
    root._astrid_fonts = keep  # type: ignore[attr-defined]  # a named font lives as long as its Python object


# --------------------------------------------------------------------------------------------- drawn shapes
class Painter:
    """Antialiased images (rounded boxes, marks) for the theme's elements, at the screen's scale. Tk repeats an
    image's middle to fill a widget rather than stretching it, so the boxes are drawn about as large as the widgets
    they fill: a few-pixel middle would be drawn thousands of times over a panel, which takes seconds."""

    def __init__(self, root: tk.Misc) -> None:
        self.root = root
        self.images: list[tk.PhotoImage] = []
        self.s = max(1.0, round(float(root.winfo_fpixels("1i")) / 96.0 * 4) / 4)

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.s)))

    def _photo(self, img: Any) -> tk.PhotoImage:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        photo = tk.PhotoImage(master=self.root, data=base64.b64encode(buf.getvalue()))
        self.images.append(photo)
        return photo

    def _canvas(self, w: float, h: float, bg: str | None = None) -> tuple[Any, Any, int]:
        """A drawing surface 4 times the size (for smooth edges): transparent, or opaque ``bg``. An opaque image
        is copied to the screen as it is; one with transparent pixels is blended, which is slow over large areas."""
        from PIL import Image, ImageDraw
        k = 4
        img = Image.new("RGBA", (self.px(w) * k, self.px(h) * k), bg or (0, 0, 0, 0))
        return img, ImageDraw.Draw(img), k

    def _done(self, img: Any, k: int, opaque: bool = False) -> tk.PhotoImage:
        from PIL import Image
        if opaque:
            small = img.convert("RGB").resize((img.width // k, img.height // k), Image.LANCZOS)
        else:
            small = img.convert("RGBa").resize((img.width // k, img.height // k), Image.LANCZOS).convert("RGBA")
        return self._photo(small)

    def box(self, w: float, h: float, r: float, fill: str, edge: str | None = None, width: float = 1,
            corners: tuple[bool, bool, bool, bool] = (True, True, True, True),
            sides: tuple[bool, bool, bool, bool] = (True, True, True, True), bg: str | None = SURFACE
            ) -> tk.PhotoImage:
        """A box with rounded ``corners`` (top left, top right, bottom right, bottom left) and an ``edge`` on
        ``sides`` (left, top, right, bottom), on the color ``bg`` around it (None: transparent there)."""
        img, d, k = self._canvas(w, h, bg)
        W, H = img.size
        R = self.px(r) * k
        B = self.px(width) * k if edge else 0
        if edge:
            d.rounded_rectangle((0, 0, W - 1, H - 1), radius=R, fill=edge, corners=corners)
        left, top, right, bottom = (B if on else 0 for on in sides)
        d.rounded_rectangle((left, top, W - 1 - right, H - 1 - bottom), radius=max(R - B, 0), fill=fill,
                            corners=corners)
        return self._done(img, k, opaque=bg is not None)

    def check(self, on: bool, fill: str, edge: str, mark: str = "#FFFFFF", radio: bool = False) -> tk.PhotoImage:
        """A check box (or a round radio mark) 16 px across."""
        img, d, k = self._canvas(16, 16)
        W = img.width
        B = self.px(1) * k
        if radio:
            d.ellipse((0, 0, W - 1, W - 1), fill=edge)
            d.ellipse((B, B, W - 1 - B, W - 1 - B), fill=fill)
            if on:
                c, r = W / 2, W * 0.2
                d.ellipse((c - r, c - r, c + r, c + r), fill=mark)
        else:
            R = self.px(4) * k
            d.rounded_rectangle((0, 0, W - 1, W - 1), radius=R, fill=edge)
            d.rounded_rectangle((B, B, W - 1 - B, W - 1 - B), radius=R - B, fill=fill)
            if on:
                pts = [(W * 0.26, W * 0.52), (W * 0.43, W * 0.68), (W * 0.75, W * 0.34)]
                d.line(pts, fill=mark, width=max(int(W * 0.11), 2), joint="curve")
        return self._done(img, k)

    def chevron(self, color: str, size: float = 16) -> tk.PhotoImage:
        img, d, k = self._canvas(size, size)
        W = img.width
        d.line([(W * 0.3, W * 0.4), (W * 0.5, W * 0.6), (W * 0.7, W * 0.4)], fill=color, width=max(int(W * 0.09), 2),
               joint="curve")
        return self._done(img, k)

    def dot(self, color: str, size: float = 7) -> tk.PhotoImage:
        img, d, k = self._canvas(size, size)
        d.ellipse((0, 0, img.width - 1, img.height - 1), fill=color)
        return self._done(img, k)


# --------------------------------------------------------------------------------------------- the ttk theme
def apply(root: tk.Tk) -> Painter:
    """The theme for ``root`` and every window opened from it. Call before the widgets are made (the option
    database colors the classic Tk widgets as they are created). Returns the painter, whose images must live as
    long as the window."""
    load_fonts()
    _fonts(root)
    root.configure(background=BG)
    style = ttk.Style(root)
    if "astrid" not in style.theme_names():
        style.theme_create("astrid", parent="clam")
    style.theme_use("astrid")
    p = Painter(root)
    root._astrid_painter = p  # type: ignore[attr-defined]  # Tk drops images nothing refers to

    style.configure(".", background=SURFACE, foreground=INK, font="TkDefaultFont", bordercolor=LINE,
                    lightcolor=SURFACE, darkcolor=SURFACE, troughcolor=SURFACE2, focuscolor=ACCENT,
                    selectbackground=ACCENT_SOFT, selectforeground=INK, fieldbackground=SURFACE2, insertcolor=INK,
                    arrowcolor=MUTED)
    style.map(".", foreground=[("disabled", FAINT)])
    style.configure("TFrame", background=SURFACE)
    style.configure("Page.TFrame", background=BG)
    style.configure("TLabel", background=SURFACE, foreground=INK)
    style.configure("Muted.TLabel", foreground=MUTED, font="AstridSmall")
    style.configure("Field.TLabel", foreground=MUTED, font="AstridLabel")
    style.configure("Heading.TLabel", font="AstridHeading")
    style.configure("Title.TLabel", font="AstridTitle")
    style.configure("Strong.TLabel", font="AstridStrong")
    style.configure("Page.TLabel", background=BG)
    style.configure("PageMuted.TLabel", background=BG, foreground=MUTED, font="AstridSmall")
    style.configure("TSeparator", background=LINE)

    # panels: white, a thin edge, rounded corners
    style.element_create("Panel.border", "image", p.box(240, 240, 10, SURFACE, LINE, bg=BG), border=p.px(12),
                         width=p.px(28), height=p.px(28),
                         padding=p.px(4), sticky="nsew")
    style.layout("Panel.TFrame", [("Panel.border", {"sticky": "nsew"})])
    style.element_create("Well.border", "image", p.box(200, 90, 6, SURFACE2, LINE), border=p.px(8),
                         width=p.px(20), height=p.px(20),
                         padding=p.px(3), sticky="nsew")
    style.layout("Well.TFrame", [("Well.border", {"sticky": "nsew"})])
    style.configure("Well.TFrame", background=SURFACE)

    # buttons: white with an edge that turns blue under the pointer; the main one blue; Stop red
    def button(name: str, fill: str, edge: str, hover: tuple[str, str], pressed: tuple[str, str],
               off: tuple[str, str], focus: str = ACCENT) -> None:
        def img(f: str, e: str, w: float = 1) -> tk.PhotoImage:
            return p.box(120, 44, 7, f, e, w)
        style.element_create(f"{name}.button", "image", img(fill, edge), ("disabled", img(*off)),
                             ("pressed", img(*pressed)), ("active", img(*hover)), ("focus", img(fill, focus, 2)),
                             border=p.px(9), padding=p.px(1), width=p.px(20), height=p.px(20), sticky="nsew")
    button("Plain", SURFACE, LINE_STRONG, (SURFACE, ACCENT), (SURFACE2, ACCENT), (SURFACE, LINE))
    button("Primary", ACCENT, ACCENT, (ACCENT_HOVER, ACCENT_HOVER), (ACCENT_PRESSED, ACCENT_PRESSED),
           (ACCENT_OFF, ACCENT_OFF), focus=ACCENT_PRESSED)
    button("Danger", SURFACE, LINE_STRONG, (STOP_SOFT, STOP), (STOP_SOFT, STOP), (SURFACE, LINE), focus=STOP)
    button("On", ACCENT_SOFT, ACCENT, (ACCENT_SOFT, ACCENT), (ACCENT_SOFT, ACCENT_PRESSED), (SURFACE, LINE))
    pad, small = (p.px(14), p.px(6)), (p.px(10), p.px(3))
    for stylename, element, padding, font in (("TButton", "Plain", pad, "AstridMedium"),
                                              ("Primary.TButton", "Primary", (p.px(20), p.px(6)), "AstridStrong"),
                                              ("Danger.TButton", "Danger", pad, "AstridMedium"),
                                              ("Small.TButton", "Plain", small, "AstridSmall"),
                                              ("On.Small.TButton", "On", small, "AstridSmall")):
        style.layout(stylename, [(f"{element}.button", {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        style.configure(stylename, padding=padding, font=font, anchor="center", foreground=INK)
    style.configure("Primary.TButton", foreground="#FFFFFF")
    style.map("Primary.TButton", foreground=[("disabled", "#FFFFFF")])
    style.configure("Danger.TButton", foreground=STOP)
    style.configure("On.Small.TButton", foreground=ACCENT)
    style.configure("Link.TButton", foreground=ACCENT, background=SURFACE, bordercolor=SURFACE, lightcolor=SURFACE,
                    darkcolor=SURFACE, padding=(0, p.px(2)), focusthickness=0, focuscolor=SURFACE,
                    font="AstridMedium")
    style.map("Link.TButton", foreground=[("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
              background=[("active", SURFACE), ("pressed", SURFACE)], lightcolor=[("active", SURFACE)],
              darkcolor=[("active", SURFACE)], bordercolor=[("active", SURFACE), ("focus", SURFACE)])
    for link in ("Link.TButton", "PageLink.TButton"):          # text only: clam's plain border, in the background
        style.layout(link, [("Button.border", {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
    style.configure("PageLink.TButton", foreground=ACCENT, background=BG, bordercolor=BG, lightcolor=BG,
                    darkcolor=BG, padding=(0, p.px(2)), focusthickness=0, focuscolor=BG, font="AstridMedium")
    style.map("PageLink.TButton", foreground=[("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
              background=[("active", BG), ("pressed", BG)], lightcolor=[("active", BG)],
              darkcolor=[("active", BG)], bordercolor=[("active", BG), ("focus", BG)])

    # the page tabs in the header: pills, dark when chosen
    pill = {k: p.box(140, 32, 13, f, e) for k, (f, e) in
            {"normal": (SURFACE, LINE), "hover": (SURFACE, LINE_STRONG), "on": (INK, INK)}.items()}
    style.element_create("Nav.button", "image", pill["normal"], ("selected", pill["on"]), ("active", pill["hover"]),
                         border=(p.px(15), p.px(13)), padding=p.px(1), width=p.px(32), height=p.px(28),
                         sticky="nsew")
    style.layout("Nav.Toolbutton", [("Nav.button", {"sticky": "nsew", "children": [
        ("Toolbutton.padding", {"sticky": "nsew", "children": [("Toolbutton.label", {"sticky": "nsew"})]})]})])
    style.configure("Nav.Toolbutton", padding=(p.px(16), p.px(5)), font="AstridMedium", foreground=INK,
                    anchor="center")
    style.map("Nav.Toolbutton", foreground=[("selected", BG)])

    # choices in a row (a segmented control): the chosen one blue
    for part, corners, sides in (("SegL", (True, False, False, True), (True, True, True, True)),
                                 ("SegM", (False, False, False, False), (False, True, True, True)),
                                 ("SegR", (False, True, True, False), (False, True, True, True))):
        def seg(fill: str, corners: Any = corners, sides: Any = sides) -> tk.PhotoImage:
            return p.box(110, 36, 7, fill, LINE_STRONG, 1, corners=corners, sides=sides)
        style.element_create(f"{part}.button", "image", seg(SURFACE), ("disabled", seg(SURFACE2)),
                             ("selected", seg(ACCENT)), ("active", seg(SURFACE2)), border=p.px(9),
                             padding=p.px(1), width=p.px(20), height=p.px(20), sticky="nsew")
        style.layout(f"{part}.Toolbutton", [(f"{part}.button", {"sticky": "nsew", "children": [
            ("Toolbutton.padding", {"sticky": "nsew", "children": [("Toolbutton.label", {"sticky": "nsew"})]})]})])
        style.configure(f"{part}.Toolbutton", padding=(p.px(12), p.px(5)), font="AstridMedium", foreground=INK,
                        anchor="center")
        style.map(f"{part}.Toolbutton", foreground=[("disabled", FAINT), ("selected", "#FFFFFF")])

    # fields: a pale fill, a thin edge, blue when typing
    field = p.box(220, 36, 6, SURFACE2, LINE)
    style.element_create("Field.field", "image", field, ("disabled", p.box(220, 36, 6, BG, LINE)),
                         ("focus", p.box(220, 36, 6, SURFACE, ACCENT, 2)), border=p.px(8),
                         padding=p.px(1), width=p.px(20), height=p.px(20), sticky="nsew")
    style.layout("TEntry", [("Field.field", {"sticky": "nsew", "children": [
        ("Entry.padding", {"sticky": "nsew", "children": [("Entry.textarea", {"sticky": "nsew"})]})]})])
    style.configure("TEntry", padding=(p.px(9), p.px(5)), foreground=INK, insertcolor=INK)
    style.element_create("Chevron.downarrow", "image", p.chevron(MUTED), ("disabled", p.chevron(FAINT)),
                         sticky="", padding=(0, 0, p.px(6), 0))
    style.layout("TCombobox", [("Field.field", {"sticky": "nsew", "children": [
        ("Chevron.downarrow", {"side": "right", "sticky": "ns"}),
        ("Combobox.padding", {"sticky": "nsew", "children": [("Combobox.textarea", {"sticky": "nsew"})]})]})])
    style.configure("TCombobox", padding=(p.px(9), p.px(5)), foreground=INK)
    style.map("TCombobox", selectbackground=[("readonly", SURFACE2)], selectforeground=[("readonly", INK)],
              foreground=[("disabled", FAINT), ("readonly", INK)])
    style.configure("ComboboxPopdownFrame", relief="solid", borderwidth=1, bordercolor=LINE_STRONG)
    for key, value in (("background", SURFACE), ("foreground", INK), ("selectBackground", ACCENT_SOFT),
                       ("selectForeground", INK), ("font", "TkDefaultFont"), ("borderWidth", 0)):
        root.option_add(f"*TCombobox*Listbox.{key}", value)

    # check boxes and round choices
    for kind, radio in (("Check", False), ("Radio", True)):
        def mark(on: bool, fill: str, edge: str, radio: bool = radio) -> tk.PhotoImage:
            return p.check(on, fill, edge, mark=ACCENT if radio else "#FFFFFF", radio=radio)
        on_fill = SURFACE if radio else ACCENT
        style.element_create(f"{kind}.indicator", "image", mark(False, SURFACE, LINE_STRONG),
                             ("disabled", "selected", mark(True, SURFACE2 if radio else ACCENT_OFF, ACCENT_OFF)),
                             ("disabled", mark(False, SURFACE2, LINE)),
                             ("selected", mark(True, on_fill, ACCENT)),
                             ("active", mark(False, SURFACE, ACCENT)),
                             sticky="", padding=(0, 0, p.px(8), 0))
        widget = "Checkbutton" if kind == "Check" else "Radiobutton"
        style.layout(f"T{widget}", [(f"{widget}.padding", {"sticky": "nsew", "children": [
            (f"{kind}.indicator", {"side": "left", "sticky": ""}),
            (f"{widget}.label", {"side": "left", "sticky": "nsew"})]})])
        style.configure(f"T{widget}", padding=(0, p.px(2)), background=SURFACE, foreground=INK)
        style.map(f"T{widget}", background=[("active", SURFACE)])

    # scroll bars: a thin rounded thumb with no arrows
    for orient, w, h in (("Vertical", 8, 200), ("Horizontal", 200, 8)):
        thumb = {k: p.box(w, h, 4, c, bg=None) for k, c in (("n", LINE_STRONG), ("a", EDGE), ("p", MUTED))}
        across, along = (p.px(min(w, h)), p.px(16))
        size = {"width": across, "height": along} if orient == "Vertical" else {"width": along, "height": across}
        style.element_create(f"{orient}.Scrollbar.thumb", "image", thumb["n"], ("pressed", thumb["p"]),
                             ("active", thumb["a"]), border=p.px(4), sticky="nsew", **size)
        style.element_create(f"{orient}.Scrollbar.trough", "image", p.box(w + 4, h + 4, 0, SURFACE),
                             border=p.px(2), padding=p.px(2), width=p.px(12), height=p.px(12), sticky="nsew")
        style.element_create(f"Page{orient}.Scrollbar.trough", "image", p.box(w + 4, h + 4, 0, BG),
                             border=p.px(2), padding=p.px(2), width=p.px(12), height=p.px(12), sticky="nsew")
        sticky = "ns" if orient == "Vertical" else "ew"
        for prefix, trough in (("", f"{orient}.Scrollbar.trough"), ("Page.", f"Page{orient}.Scrollbar.trough")):
            style.layout(f"{prefix}{orient}.TScrollbar", [(trough, {"sticky": sticky, "children": [
                (f"{orient}.Scrollbar.thumb", {"expand": "1", "sticky": "nsew"})]})])

    # the progress bar: thin and rounded
    style.element_create("Horizontal.Progressbar.trough", "image", p.box(240, 8, 4, ACCENT_SOFT),
                         border=(p.px(5), p.px(3)), padding=0, width=p.px(20), height=p.px(8), sticky="ew")
    style.element_create("Horizontal.Progressbar.pbar", "image", p.box(240, 8, 4, ACCENT, bg=None),
                         border=(p.px(5), p.px(3)), padding=0, width=p.px(2), height=p.px(8), sticky="nsew")
    style.layout("Horizontal.TProgressbar", [("Horizontal.Progressbar.trough", {"sticky": "nsew", "children": [
        ("Horizontal.Progressbar.pbar", {"side": "left", "sticky": "ns"})]})])

    # status pills: a colored dot and a word
    for kind, (fg, fill, edge) in STATUS.items():
        style.element_create(f"Pill{kind}.border", "image", p.box(110, 26, 11, fill, edge), border=p.px(11),
                             padding=p.px(1), width=p.px(24), height=p.px(22), sticky="nsew")
        style.layout(f"{kind.title()}.Pill.TLabel", [(f"Pill{kind}.border", {"sticky": "nsew", "children": [
            ("Label.padding", {"sticky": "nsew", "children": [("Label.label", {"sticky": "nsew"})]})]})])
        style.configure(f"{kind.title()}.Pill.TLabel", foreground=fg, font="AstridLabel", padding=(p.px(9), p.px(2)),
                        background=SURFACE)
    root._astrid_dots = {k: p.dot(fg) for k, (fg, _f, _e) in STATUS.items()}  # type: ignore[attr-defined]
    root._astrid_chevron = p.chevron(MUTED, 14)  # type: ignore[attr-defined]  # a button that opens a menu

    # pages: a notebook without its tabs (the header switches pages); the results' panes
    style.configure("Bare.TNotebook", background=BG, borderwidth=0, padding=0, tabmargins=0, bordercolor=BG,
                    lightcolor=BG, darkcolor=BG)
    style.layout("Bare.TNotebook.Tab", [])
    style.configure("TPanedwindow", background=BG)
    style.configure("Sash", sashthickness=p.px(12), gripcount=0, background=BG, bordercolor=BG, lightcolor=BG,
                    darkcolor=BG)

    # the classic Tk widgets: lists, the messages, menus, dialogs
    for key, value in (("*Listbox.background", SURFACE), ("*Listbox.foreground", INK),
                       ("*Listbox.selectBackground", ACCENT_SOFT), ("*Listbox.selectForeground", INK),
                       ("*Listbox.borderWidth", 0), ("*Listbox.highlightThickness", 0),
                       ("*Listbox.activeStyle", "none"), ("*Listbox.font", "TkDefaultFont"),
                       ("*Text.background", CODE_BG), ("*Text.foreground", INK), ("*Text.borderWidth", 0),
                       ("*Text.highlightThickness", 0), ("*Text.font", "AstridMono"),
                       ("*Menu.background", SURFACE), ("*Menu.foreground", INK),
                       ("*Menu.activeBackground", ACCENT_SOFT), ("*Menu.activeForeground", INK),
                       ("*Menu.relief", "flat"), ("*Menu.font", "TkMenuFont"),
                       ("*Toplevel.background", BG)):
        root.option_add(key, value)
    return p


def set_status(label: ttk.Label, kind: str, text: str) -> None:
    """A status pill (``kind``: ready, busy, done, error or stopped) saying ``text``."""
    dots = getattr(label._root(), "_astrid_dots", {})
    label.configure(style=f"{kind.title()}.Pill.TLabel", text=text.upper(), image=dots.get(kind, ""),
                    compound="left")


# --------------------------------------------------------------------------------------------- building blocks
def panel(parent: tk.Misc, title: str | None = None, note: str | None = None, step: str | None = None,
          right: Any = None, pad: tuple[int, int] | None = None) -> tuple[ttk.Frame, ttk.Frame, ttk.Frame | None]:
    """A panel: (the panel, its body, its heading row or None). The heading row holds ``step`` (a number),
    ``title``, a ``note`` in gray and, when ``right`` is given, ``right(head)``'s widgets at its right end; a
    thin line divides it from the body."""
    px = parent._root()._astrid_painter.px  # type: ignore[attr-defined]
    outer = ttk.Frame(parent, style="Panel.TFrame", padding=px(4))     # clear of the rounded edge
    outer.columnconfigure(0, weight=1)
    head = None
    row = 0
    if title:
        head = ttk.Frame(outer, padding=(px(14), px(10), px(12), px(9)))
        head.grid(row=0, column=0, sticky="ew")
        if step:
            ttk.Label(head, text=step, style="Field.TLabel", foreground=ACCENT).pack(side="left", padx=(0, px(8)))
        ttk.Label(head, text=title, style="Heading.TLabel").pack(side="left")
        if note:
            ttk.Label(head, text=note, style="Muted.TLabel").pack(side="left", padx=(px(10), 0), pady=(px(2), 0))
        if right is not None:
            right(head)
        ttk.Separator(outer).grid(row=1, column=0, sticky="ew")
        row = 2
    body = ttk.Frame(outer, padding=pad or (px(14), px(12), px(14), px(14)))
    body.grid(row=row, column=0, sticky="nsew")
    outer.rowconfigure(row, weight=1)
    return outer, body, head


def segmented(parent: tk.Misc, var: tk.Variable, options: list[tuple[str, str]], command: Any = None) -> ttk.Frame:
    """Choices in a row, the chosen one blue."""
    row = ttk.Frame(parent)
    for i, (value, text) in enumerate(options):
        part = "SegL" if i == 0 else ("SegR" if i == len(options) - 1 else "SegM")
        ttk.Radiobutton(row, text=text, value=value, variable=var, command=command,
                        style=f"{part}.Toolbutton").pack(side="left")
    return row


def scrollbar(parent: tk.Misc, target: Any, **grid: Any) -> ttk.Scrollbar:
    """A vertical scroll bar for ``target`` (a list or a text), placed with ``grid``; it shows only when there is
    something to scroll."""
    bar = ttk.Scrollbar(parent, command=target.yview)

    def moved(first: str, last: str) -> None:
        if float(first) <= 0.0 and float(last) >= 1.0:
            bar.grid_remove()
        else:
            bar.grid()
        bar.set(first, last)
    target.configure(yscrollcommand=moved)
    bar.grid(**grid)
    return bar


class ScrollColumn(ttk.Frame):
    """A column (``inner``) that scrolls with the wheel or the trackpad when it is taller than the window; the
    scroll bar shows only then."""

    def __init__(self, parent: tk.Misc, width: int = 480) -> None:
        super().__init__(parent, style="Page.TFrame")
        self.canvas = tk.Canvas(self, background=BG, highlightthickness=0, borderwidth=0, yscrollincrement=24,
                                width=width, height=200)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview, style="Page.Vertical.TScrollbar")
        self.inner = ttk.Frame(self.canvas, style="Page.TFrame")
        self._item = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self._moved)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.bar.grid(row=0, column=1, sticky="ns", padx=(4, 0))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.inner.bind("<Configure>", self._region)
        self.canvas.bind("<Configure>", self._width)
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._scroll(e, -1), add="+")
        self.bind_all("<Button-5>", lambda e: self._scroll(e, 1), add="+")
        try:                                                   # Tk 9: trackpads send their own events
            self.bind_all("<TouchpadScroll>", self._touchpad, add="+")
        except tk.TclError:
            pass

    def _region(self, _event: Any) -> None:
        region = self.canvas.bbox("all")
        if region and tuple(region) != tuple(int(float(v)) for v in self.tk.splitlist(self.canvas["scrollregion"])):
            self.canvas.configure(scrollregion=region)

    def _width(self, event: Any) -> None:
        if int(float(self.canvas.itemcget(self._item, "width") or 0)) != event.width:
            self.canvas.itemconfigure(self._item, width=event.width)

    def _moved(self, first: str, last: str) -> None:
        need = not (float(first) <= 0.0 and float(last) >= 1.0)
        if need != bool(self.bar.winfo_ismapped()):           # a change of layout only when it changes
            if need:
                self.bar.grid()
            else:
                self.bar.grid_remove()
        self.bar.set(first, last)

    def _mine(self, event: Any) -> bool:
        """The pointer is over the column, and not over a list or text that scrolls itself."""
        widget = event.widget
        if not str(widget).startswith(str(self.canvas)):
            return False
        return not (isinstance(widget, tk.Misc) and widget.winfo_class() in ("Listbox", "Text", "TCombobox"))

    def _scroll(self, event: Any, units: int) -> None:
        if units and self._mine(event) and self.canvas.yview() != (0.0, 1.0):
            self.canvas.yview_scroll(units, "units")

    def _wheel(self, event: Any) -> None:
        delta = int(event.delta)
        self._scroll(event, -int(delta / 120) if abs(delta) >= 120 else -delta)

    def _touchpad(self, event: Any) -> None:
        try:
            _dx, dy = (int(v) for v in self.tk.splitlist(self.tk.call("tk::PreciseScrollDeltas", event.delta)))
        except (tk.TclError, ValueError):
            return
        if dy:
            self._scroll(event, -1 if dy > 0 else 1)


class FigureTools:
    """Buttons for a matplotlib figure's view: reset, zoom to a rectangle, pan, save a picture. They drive
    matplotlib's own navigation, whose classic toolbar stays hidden."""

    def __init__(self, parent: tk.Misc, canvas: Any) -> None:
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        self.nav = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        self.frame = ttk.Frame(parent)
        self.b_zoom = ttk.Button(self.frame, text="Zoom", style="Small.TButton", command=self._zoom)
        self.b_pan = ttk.Button(self.frame, text="Pan", style="Small.TButton", command=self._pan)
        reset = ttk.Button(self.frame, text="Reset view", style="Small.TButton", command=self.nav.home)
        save = ttk.Button(self.frame, text="Save picture...", style="Small.TButton", command=self.nav.save_figure)
        for b in (reset, self.b_zoom, self.b_pan, save):
            b.pack(side="left", padx=(6, 0))

    def _zoom(self) -> None:
        self.nav.zoom()
        self._mark()

    def _pan(self) -> None:
        self.nav.pan()
        self._mark()

    def _mark(self) -> None:
        mode = str(getattr(self.nav, "mode", ""))
        self.b_zoom.configure(style="On.Small.TButton" if mode == "zoom rect" else "Small.TButton")
        self.b_pan.configure(style="On.Small.TButton" if mode == "pan/zoom" else "Small.TButton")


# --------------------------------------------------------------------------------------------- figures
def figure_fonts() -> None:
    """matplotlib's text in IBM Plex Sans (the bundled files), else the system's sans-serif."""
    import matplotlib
    from matplotlib import font_manager
    for f in sorted(FONT_DIR.glob("IBMPlexSans*.ttf")):
        try:
            font_manager.fontManager.addfont(str(f))
        except (OSError, RuntimeError, ValueError):
            pass
    have = {f.name for f in font_manager.fontManager.ttflist}
    names = [n for n in ("IBM Plex Sans", "Segoe UI", "Helvetica Neue", "Arial") if n in have]
    matplotlib.rcParams["font.family"] = [*names, "DejaVu Sans"]


def style_axes(ax: Any) -> None:
    """Light axes: thin gray lines, gray tick labels, no box."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE_STRONG)
    ax.tick_params(colors=LINE_STRONG, labelcolor=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


# --------------------------------------------------------------------------------------------- the icon
def set_icon(root: tk.Tk) -> None:
    """The window's (and the taskbar's or Dock's) icon: an astrocyte, a round body with processes, white on blue."""
    try:
        from PIL import Image, ImageDraw
        size = 256
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((8, 8, size - 8, size - 8), radius=58, fill=ACCENT)
        c = size / 2
        for k in range(7):
            a = 2 * math.pi * k / 7 - math.pi / 2
            reach = 92 + (10 if k % 2 else 0)
            x2, y2 = c + reach * math.cos(a), c + reach * math.sin(a)
            draw.line((c, c, x2, y2), fill="white", width=14)
            draw.ellipse((x2 - 11, y2 - 11, x2 + 11, y2 + 11), fill="white")
        draw.ellipse((c - 44, c - 44, c + 44, c + 44), fill="white")
        draw.ellipse((c - 17, c - 17, c + 17, c + 17), fill=ACCENT)
        photos = []
        for px in (64, 32, 16):
            buf = io.BytesIO()
            img.resize((px, px), Image.LANCZOS).save(buf, format="PNG")
            photos.append(tk.PhotoImage(master=root, data=base64.b64encode(buf.getvalue())))
        root.iconphoto(True, *photos)
        root._astrid_icons = photos  # type: ignore[attr-defined]  # kept, or Tk drops the images
    except Exception:  # noqa: BLE001 - the icon is decoration
        pass
