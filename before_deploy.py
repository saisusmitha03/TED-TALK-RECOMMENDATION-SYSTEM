"""
before_deploy.py - gets the project ready for hosting, license included.

Run once from your project folder:    python before_deploy.py
Safe to run twice. Nothing of yours is deleted.

  1. requirements.txt: Windows-only packages (like pywinpty) can't install on the hosting
     computer (Linux). It lists them and, ONLY if you type YES, adds  ; sys_platform == "win32"
     to those lines. Windows installs them as before. No package is removed. A backup is saved.
  2. Creates the LICENSE file (MIT, for your code).
  3. Adds a short License section at the END of your README (and a contents entry).
"""

import re
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
REQ, README, LICENSE = BASE / "requirements.txt", BASE / "README.md", BASE / "LICENSE"
BACKUP = BASE / "backup_before_task12"
WINDOWS_ONLY = {"pywin32", "pywinpty", "pypiwin32", "pywin32-ctypes", "win-inet-pton", "pyreadline",
                "pyreadline3", "windows-curses", "winshell", "wmi", "comtypes"}
MARKER = '; sys_platform == "win32"'

MIT = """MIT License

Copyright (c) 2026 Mutyala Sai Susmitha

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

README_LICENSE = """

---

## License

The source code is released under the [MIT License](LICENSE).
The TED talk data comes from a public dataset and stays subject to TED's and the dataset's own terms.
The MIT License covers the code only.
"""


def read_any(path):
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "cp1252"


def pkg(line):
    line = line.strip()
    if not line or line.startswith(("#", "-")):
        return None
    return re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].lower().replace("_", "-")


def step_requirements():
    print("1 of 3: requirements.txt for hosting")
    if not REQ.exists():
        print("   STOP: requirements.txt not found.")
        return False
    text, enc = read_any(REQ)
    lines = text.splitlines(keepends=True)
    names = [pkg(l) for l in lines]
    bad = [i for i, n in enumerate(names) if n in WINDOWS_ONLY and ";" not in lines[i]]
    no_sklearn = not any(n in ("scikit-learn", "sklearn") for n in names)
    if not bad and not no_sklearn:
        print("   OK: nothing needs fixing.")
        return True
    for i in bad:
        print("   Windows-only package:", lines[i].strip())
    if no_sklearn:
        print("   scikit-learn is missing (the app needs it)")
    print('   Fix = add  ; sys_platform == "win32"  to those lines (nothing removed), add scikit-learn if missing.')
    if input("   Type YES and press Enter to apply (or just Enter to skip): ").strip().upper() != "YES":
        print("   skipped. Nothing changed.")
        return True
    BACKUP.mkdir(exist_ok=True)
    copy = BACKUP / "requirements_before_hosting_fix.txt"
    if not copy.exists():
        shutil.copy2(REQ, copy)
    nl = "\r\n" if "\r\n" in text else "\n"
    for i in bad:
        lines[i] = lines[i].rstrip("\r\n") + MARKER + nl
    if no_sklearn:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += nl
        lines.append("scikit-learn" + nl)
    REQ.write_text("".join(lines), encoding=enc, newline="")
    print("   applied. Backup: backup_before_task12/requirements_before_hosting_fix.txt")
    return True


def step_license():
    print("2 of 3: LICENSE file")
    if LICENSE.exists():
        print("   a LICENSE file already exists. Left as it is.")
    else:
        LICENSE.write_text(MIT, encoding="utf-8", newline="\n")
        print("   created LICENSE (MIT)")


def step_readme():
    print("3 of 3: README license section")
    if not README.exists():
        print("   STOP: README.md not found.")
        return False
    text, enc = read_any(README)
    if "\n## License" in text.replace("\r\n", "\n"):
        print("   already has a License section")
        return True
    crlf = "\r\n" in text
    t = text.replace("\r\n", "\n")
    toc = "[Acknowledgements](#acknowledgements)"
    m = re.search(r"^(\d+)\. " + re.escape(toc) + r"[^\n]*$", t, flags=re.M)
    if m:
        t = t[:m.end()] + f"\n{int(m.group(1)) + 1}. [License](#license)" + t[m.end():]
        print("   added a License entry to the contents list")
    t = t.rstrip("\n") + "\n" + README_LICENSE
    if crlf:
        t = t.replace("\n", "\r\n")
    README.write_bytes(t.encode(enc))
    print("   added the License section at the END of the README")
    return True


if __name__ == "__main__":
    print("=" * 60 + "\nBEFORE DEPLOY\n" + "=" * 60)
    if step_requirements():
        step_license()
        if step_readme():
            print("=" * 60 + "\nDONE. Next: copy to the repo and push (see the guide).\n" + "=" * 60)