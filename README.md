# PaRappa the Rapper for the Saturn

https://www.youtube.com/watch?v=hTB1Ok5znXY

Makes a Saturn disc image from your own copy of the US PlayStation disc. The Saturn program is in `prebuilt/`; everything
else on the disc is made from your PS1 disc by these scripts. No compiler or emulator is needed.

## 1. Install Python and ffmpeg

- Python 3.10 or later: https://www.python.org (on Linux, also your distribution's `python3-venv` package).
- ffmpeg, on your PATH: https://ffmpeg.org (macOS: `brew install ffmpeg`; Ubuntu or Debian: `sudo apt install ffmpeg`;
  Windows: download it and add its `bin` folder to PATH).

## 2. Set up Python's packages (once)

In this folder:

macOS and Linux:

    python3 -m venv venv
    venv/bin/pip install -r requirements.txt

Windows:

    py -m venv venv
    venv\Scripts\pip install -r requirements.txt

## 3. Make the disc

Give it your PS1 disc image, its `.cue` or its `.bin` (US release, raw MODE2/2352):

macOS and Linux:

    venv/bin/python kit/make_disc.py "PaRappa the Rapper (USA).cue"

Windows:

    venv\Scripts\python kit\make_disc.py "PaRappa the Rapper (USA).cue"

It takes 20 to 30 minutes and prints each step. When it is done it prints where the Saturn disc is:
`out/parappa.cue` and `out/parappa.iso`, in this folder.

The disc shows the Saturn's buttons (A, B, C and Y) where the game shows the PS1's square, cross, circle and triangle.
Add `--ps1-buttons` to keep the PS1's.

If it stops with a message, the message says what is wrong: most often the disc image is not the US release or is
damaged, or ffmpeg is not on the PATH.

## 4. Play it

The disc needs the Saturn's 4 MB RAM cartridge. Without it the program stops after the Sega logo with "no 4 MB
cartridge". In Mednafen, start it with `-ss.cart extram4`.

## License

The scripts here are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
license (CC BY-NC-SA 4.0): see `LICENSE`. You may use, share and change them, not for commercial purposes, with credit,
and changed versions under the same license.

The license covers this project's own work only. PaRappa the Rapper, its pictures, sounds, music and text belong to
their owners and are not covered. None of them is in this folder: they come from your own copy of the game.
