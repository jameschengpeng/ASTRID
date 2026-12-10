# The window's fonts

IBM Plex Sans (Regular, Medium, SemiBold, Bold), IBM Plex Sans Condensed (SemiBold, Bold) and IBM Plex Mono (Regular,
Medium), by IBM. These are the unmodified TrueType files of IBM's releases on GitHub (github.com/IBM/plex, the
`fonts/complete/ttf` folders of `@ibm/plex-sans@1.3.6`, `@ibm/plex-sans-condensed@2.3.1` and `@ibm/plex-mono@2.5.0`).

They are licensed under the SIL Open Font License 1.1 with the Reserved Font Name "Plex" (`OFL.txt`), not under
ASTRID's MIT license. The window loads them for itself only (`astrid.gui.theme.load_fonts`); nothing is installed on
the computer. Without them it falls back to the system's fonts.
