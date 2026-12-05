# Bundled dependency wheels

These files let the Windows build install exclusively from wheels. They target
CPython 3.11 x64 Windows, except wget which is pure Python. They are local
repackagings, not upstream-published Windows wheels.

| Wheel | SHA256 |
| --- | --- |
| `aacgmv2-2.6.3-cp311-cp311-win_amd64.whl` | `bbeae50b0454195eb531076889e43f2718ef24121962da59df198df99c3e8587` |
| `wget-3.2-py3-none-any.whl` | `6c693c4e563b63ab9f399b3a4f30f74d54b21c842dfc02f9753b136d5de5e2f7` |

## Sources and provenance

- [ExploreMag Windows release, windows-2026-12-05](https://github.com/cosmocer/ExploreMag/releases/download/windows-2026-12-05/ExploreMag-Windows.zip)
  SHA256: `83b32682adaaab66085375d082e05cb560959ada215f4c542de980e0fbf5fee8`.
  Supplies the unchanged `ExploreMag/_internal/aacgmv2/_aacgmv2.cp311-win_amd64.pyd`
  (SHA256 `8e8341cbf0dc69c6d727ee03185e57b0777c807f93937a786724d126d8f56f0d`)
  and AACGM 2.6.3 distribution metadata. This is the project's own shipped
  extension, not an arbitrary third-party binary. The original compiler command
  is not recorded; this procedure reproduces the wheel without recompiling it.
- [AACGM 2.6.3 upstream source](https://files.pythonhosted.org/packages/11/8c/906192eb4591e084057174e8b4493b09494b3da36d695fd3aa1ea41ad86b/aacgmv2-2.6.3.tar.gz)
  SHA256: `76fa1d616cabccd27a56dae65d0a76a18be0644380698e354e9fe415a7b44d0e`.
  Supplies unmodified Python modules and coefficient data. Includes upstream
  `LICENSE` (MIT) and `LICENSE-AstAlg.txt` in wheel distribution metadata, which
  the existing spec's `copy_metadata("aacgmv2")` also carries into the app.
- [wget 3.2 source release](https://pypi.org/project/wget/3.2/#files)
  Archive `wget-3.2.zip`, SHA256:
  `35e630eca2aa50ce998b9b1a127bb26b30dfee573702782aa982f875e3f16061`.
  Supplies unchanged `wget.py`, metadata declaring Public Domain, and README.
  It has no native extension or compilation step.

The four AACGM modules frozen in the published executable (`__init__`,
`wrapper`, `utils`, `deprecated`) were compared with the upstream 2.6.3 source
as Python 3.11 code objects, ignoring only embedded source filenames; all
matched. The regeneration script checks the input hashes, binary hash, and
byte equality of the required coefficient files against the released copies.
The extension is a PE x64 DLL exporting `PyInit__aacgmv2` and importing
`python311.dll`, Windows Universal CRT APIs, and `KERNEL32.dll`. Its imports do
not introduce a compiler or a third-party math runtime requirement. Windows
runtime loading and numerical execution must still pass the build checks.

## Regenerate on Linux or Windows

Download the three exact artifacts above, then run from `Windows_standalone`:

```bash
python3 prepare_wheels.py --release-zip /path/to/ExploreMag-Windows.zip \
  --aacgm-source /path/to/aacgmv2-2.6.3.tar.gz \
  --wget-source /path/to/wget-3.2.zip
```

On Windows use `py -3.11` and put the command on one line. Inputs must match the
recorded hashes; no network access or build backend is used by the script.
It writes deterministic ZIP entries and wheel RECORD hashes to `wheels/`.
AACGM's egg metadata is converted to wheel metadata with its required NumPy
dependency explicitly recorded. The original source and binary code stay
unchanged. Confirm the output hashes above and in `requirements-build.txt`.

Do not discard the bundled wheels when copying the checkout to Windows.
