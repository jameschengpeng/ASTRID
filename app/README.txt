ASTRID: astrocyte-informed demixing of neuronal calcium traces
==============================================================

This folder starts ASTRID's window, which runs ASTRID on your own recordings without any programming.

What you need
- Windows 10 or 11 (64-bit), or a Mac with Apple Silicon (M1 or later) and macOS 12 or later.
- The internet, once, for the first start. About 550 MB of disk.
- Nothing else: Python and everything ASTRID needs are installed by the first start.


Starting ASTRID
---------------
- Windows: double-click "Start ASTRID (Windows)".
- Mac: double-click "Start ASTRID (Mac)".

The first start installs what ASTRID needs. A window with text shows the progress: it downloads about 160 MB
(uv, a small installer program; Python; and the packages ASTRID uses), checks the installation on a small
synthetic recording, and opens ASTRID's window. It takes a few minutes. Later starts open ASTRID's window
directly, in a few seconds, also without the internet.

The first time, your computer may warn you, because these launchers are not signed with a paid developer
certificate:
- Windows: if it says "Windows protected your PC", click "More info", then "Run anyway". If it asks whether to
  run a file whose publisher could not be verified, click "Run".
- Mac: if it says the file was "Not Opened" or "cannot be opened because it is from an unidentified developer",
  click "Done" (or "OK"). Then open System Settings > Privacy & Security, scroll down to the message about
  "Start ASTRID (Mac)", click "Open Anyway" and confirm. (On macOS 14 or earlier you can instead Control-click
  the file, choose Open, then Open.) The Mac remembers your choice.


Using the window
----------------
- "Try the example" writes a small synthetic recording to a folder you choose and fills in the form; press Run.
- For your own data, fill in the form: the movie (TIFF, HDF5 or NPY, raw fluorescence) and the ROI masks (a
  Fiji ROI set, a label or binary image, or the formats of the astrid command line), or a Suite2p folder, or a
  CaImAn result; the astrocyte territory if you have it (a mask file or AQuA2's results); the frame rate, the
  pixel size and the indicator; and a folder for the results.
- "Check inputs" shows the movie's mean image with the ROI outlines, to see that they line up before a run.
- "Run" fits every ROI. The Results tab then shows the ROIs on the mean image; click one to see its plain ROI
  average (gray) and ASTRID's demixed trace (red).

Results go into a new or empty folder (or the folder of an earlier run, which is then replaced). Each run's
folder holds the traces as CSV files (one column per ROI, for Excel, Prism or MATLAB), a table of the ROIs, a
summary picture, and the command line that repeats the run without the window. Its README.txt says what each file
holds.


Where ASTRID is installed, and how to remove it
-----------------------------------------------
Everything goes into one folder of your own:
- Windows: %LOCALAPPDATA%\ASTRID   (paste this into the address bar of a File Explorer window)
- Mac: ~/Library/Application Support/ASTRID   (in the Finder: Go > Go to Folder..., then paste this)
Nothing else on the computer changes: no administrator rights are needed, and any Python you already have is
left alone. To remove ASTRID, delete that folder and the one you start ASTRID from (the copy of the repository
or the unzipped download).


Updating
--------
In a copy made with git, pull the new version ("git pull" in that folder); with the download, unzip the new
one. The next start sets up the new version by itself.


If the first start does not work
--------------------------------
Start it again: it continues where it stopped. Most failures are a missing or blocked internet connection. The
launcher uses the computer's proxy settings, and on some institutional networks it tries again with the
computer's own certificates by itself. The messages of every start are saved in the "logs" folder inside the
folder above; please send the newest one with any question. Problems and questions:
https://github.com/jameschengpeng/ASTRID/issues


With Python already set up
--------------------------
From a copy of the repository (or, once ASTRID is on PyPI, with "astrid-demix[gui]" instead of ".[gui]"):
    pip install ".[gui]"
    astrid-gui
