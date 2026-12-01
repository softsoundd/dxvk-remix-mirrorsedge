#############################################################################
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#############################################################################

# Copies the RenoDX shader library and the Mirror's Edge mod's pixel shaders into
# src/d3d9/shaders/renodx, which mirrors the layout of RenoDX's src folder so the
# shaders' relative includes resolve unchanged. Run it after changing the mod in RenoDX:
#
#   python scripts-common/sync_renodx_shaders.py --renodx <path to the renodx checkout>
#
# The destination is replaced, apart from README.md and LICENSE.
# The script prints the RenoDX commit it copied from, for the commit message.

import argparse
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DESTINATION = os.path.join(REPO_ROOT, 'src', 'd3d9', 'shaders', 'renodx')

# Source folders under RenoDX's src, and which files of them are copied.
COPIES = [
  ('shaders', lambda name: name.endswith('.hlsl')),
  (os.path.join('games', 'mirrorsedge'), lambda name: name == 'shared.h'),
  (os.path.join('games', 'mirrorsedge', 'shader'), lambda name: name.endswith('.hlsl')),
]

# Files the copy leaves in place.
KEPT = ['README.md', 'LICENSE']


def renodx_commit(renodx_root):
  try:
    commit = subprocess.run(['git', '-C', renodx_root, 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', renodx_root, 'status', '--porcelain', '--', 'src/shaders', 'src/games/mirrorsedge'],
                           capture_output=True, text=True, check=True).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return 'unknown'

  return commit + (' with uncommitted changes' if dirty else '')


def copy_tree(source_root, relative, keep):
  source = os.path.join(source_root, 'src', relative)
  if not os.path.isdir(source):
    sys.exit(f'{source} does not exist.')

  recursive = relative != os.path.join('games', 'mirrorsedge')
  copied = 0

  for directory, _, files in os.walk(source):
    for name in files:
      if not keep(name):
        continue

      relative_file = os.path.relpath(os.path.join(directory, name), os.path.join(source_root, 'src'))
      target = os.path.join(DESTINATION, relative_file)
      os.makedirs(os.path.dirname(target), exist_ok=True)
      shutil.copyfile(os.path.join(directory, name), target)
      copied += 1

    if not recursive:
      break

  return copied


def main():
  parser = argparse.ArgumentParser(description='Copies the RenoDX Mirror\'s Edge shaders into the runtime.')
  parser.add_argument('--renodx', required=True, help='Path to the RenoDX checkout')
  args = parser.parse_args()

  renodx_root = os.path.abspath(args.renodx)

  for entry in os.listdir(DESTINATION) if os.path.isdir(DESTINATION) else []:
    path = os.path.join(DESTINATION, entry)
    if entry in KEPT:
      continue
    if os.path.isdir(path):
      shutil.rmtree(path)
    else:
      os.remove(path)

  copied = sum(copy_tree(renodx_root, relative, keep) for relative, keep in COPIES)
  print(f'Copied {copied} files from RenoDX {renodx_commit(renodx_root)}.')


if __name__ == '__main__':
  main()
