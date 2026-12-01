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

# Compiles the D3D9 replacement pixel shaders into a C++ header.
#
# Each <name>_0x<CRC32>.ps_3_0.hlsl file under the input folder is compiled for ps_3_0 with the
# system's d3dcompiler_47, as RenoDX compiles it, and the header keys its bytecode by that CRC32:
# the CRC32 of the game shader it replaces. The depfile lists every shader source under the
# vendored root, since the shaders include each other and the RenoDX library.

import argparse
import ctypes
import os
import re
import sys

SHADER_PATTERN = re.compile(r'^(?P<name>.+_0x(?P<crc>[0-9A-Fa-f]{8}))\.ps_3_0\.hlsl$')

D3DCOMPILE_ENABLE_BACKWARDS_COMPATIBILITY = 1 << 12
D3DCOMPILE_OPTIMIZATION_LEVEL3 = 1 << 15
E_FAIL = -2147467259


class D3DShaderMacro(ctypes.Structure):
  _fields_ = [('Name', ctypes.c_char_p), ('Definition', ctypes.c_char_p)]


INCLUDE_OPEN = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
                                  ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint))
INCLUDE_CLOSE = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)


class IncludeHandler:
  """An ID3DInclude that resolves an include relative to the file containing it, as fxc does.

  The compiler's standard handler resolves it relative to the shader being compiled instead,
  which breaks the RenoDX shaders' nested relative includes.
  """

  def __init__(self, root_directory):
    self.root_directory = root_directory
    # Maps the address of each open file's data to the data and the file's directory.
    self.open_files = {}
    self.open_callback = INCLUDE_OPEN(self.open)
    self.close_callback = INCLUDE_CLOSE(self.close)
    self.vtable = (ctypes.c_void_p * 2)(ctypes.cast(self.open_callback, ctypes.c_void_p),
                                        ctypes.cast(self.close_callback, ctypes.c_void_p))
    self.instance = (ctypes.c_void_p * 1)(ctypes.cast(self.vtable, ctypes.c_void_p))

  def pointer(self):
    return ctypes.cast(self.instance, ctypes.c_void_p)

  def open(self, this, include_type, file_name, parent_data, data_out, size_out):
    parent = self.open_files.get(parent_data)
    directory = parent[1] if parent is not None else self.root_directory
    path = os.path.normpath(os.path.join(directory, file_name.decode('utf-8')))

    try:
      with open(path, 'rb') as f:
        data = f.read()
    except OSError:
      return E_FAIL

    buffer = ctypes.create_string_buffer(data, len(data))
    address = ctypes.addressof(buffer)
    self.open_files[address] = (buffer, os.path.dirname(path))
    data_out[0] = address
    size_out[0] = len(data)
    return 0

  def close(self, this, data):
    self.open_files.pop(data, None)
    return 0


class Compiler:
  def __init__(self):
    # Warnings from the shared library repeat for every shader, so each is printed once.
    self.reported = set()
    system32 = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
    self.dll = ctypes.WinDLL(os.path.join(system32, 'd3dcompiler_47.dll'))
    self.compile_from_file = self.dll.D3DCompileFromFile
    self.compile_from_file.restype = ctypes.c_long
    self.compile_from_file.argtypes = [
      ctypes.c_wchar_p, ctypes.POINTER(D3DShaderMacro), ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
      ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]

  @staticmethod
  def blob_bytes(blob):
    vtable = ctypes.cast(blob, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    get_pointer = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vtable[3])
    get_size = ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vtable[4])
    return ctypes.string_at(get_pointer(blob), get_size(blob))

  @staticmethod
  def release(blob):
    if blob:
      vtable = ctypes.cast(blob, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
      ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(blob)

  def compile(self, path):
    macros = (D3DShaderMacro * 3)(
      D3DShaderMacro(b'__SHADER_TARGET_MAJOR', b'3'),
      D3DShaderMacro(b'__SHADER_TARGET_MINOR', b'0'),
      D3DShaderMacro(None, None))

    code = ctypes.c_void_p()
    errors = ctypes.c_void_p()
    include_handler = IncludeHandler(os.path.dirname(os.path.abspath(path)))
    result = self.compile_from_file(
      path, macros, include_handler.pointer(), b'main', b'ps_3_0',
      D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_ENABLE_BACKWARDS_COMPATIBILITY, 0,
      ctypes.byref(code), ctypes.byref(errors))

    messages = self.blob_bytes(errors).decode('utf-8', 'replace').strip() if errors else ''
    self.release(errors)

    if result < 0 or not code:
      self.release(code)
      sys.exit(f'{path}: compilation failed (0x{result & 0xFFFFFFFF:08X})\n{messages}')

    for line in messages.splitlines():
      if line.strip() and line not in self.reported:
        self.reported.add(line)
        print(line)

    bytecode = self.blob_bytes(code)
    self.release(code)
    return bytecode


def find_shaders(input_dir):
  shaders = []

  for directory, _, files in os.walk(input_dir):
    for file in files:
      match = SHADER_PATTERN.match(file)
      if match:
        shaders.append((int(match.group('crc'), 16), match.group('name'), os.path.join(directory, file)))

  shaders.sort()

  crcs = [crc for crc, _, _ in shaders]
  duplicates = {crc for crc in crcs if crcs.count(crc) > 1}
  if duplicates:
    sys.exit('Several shaders replace ' + ', '.join(f'0x{crc:08X}' for crc in sorted(duplicates)) + '.')

  return shaders


def write_header(output, shaders):
  lines = [
    '// Generated by scripts-common/compile_d3d9_shaders.py. Do not edit.',
    '#pragma once',
    '',
    '#include <cstddef>',
    '#include <cstdint>',
    '',
    'namespace dxvk::hdr_shaders {',
    '',
    '  struct CompiledShader {',
    '    // CRC32 of the game shader this one replaces.',
    '    uint32_t crc32;',
    '    const char* name;',
    '    const uint32_t* code;',
    '    size_t size;',
    '  };',
    '',
  ]

  for index, (_, _, _, bytecode) in enumerate(shaders):
    tokens = [int.from_bytes(bytecode[i:i + 4], 'little') for i in range(0, len(bytecode), 4)]
    lines.append(f'  inline constexpr uint32_t kShader{index}[] = {{')
    for row in range(0, len(tokens), 8):
      lines.append('    ' + ' '.join(f'0x{token:08x},' for token in tokens[row:row + 8]))
    lines.append('  };')
    lines.append('')

  lines.append('  inline constexpr CompiledShader kShaders[] = {')
  for index, (crc, name, _, bytecode) in enumerate(shaders):
    lines.append(f'    {{ 0x{crc:08X}u, "{name}", kShader{index}, {len(bytecode)} }},')
  lines.append('  };')
  lines.append('')
  lines.append('}')
  lines.append('')

  text = '\n'.join(lines)

  # An unchanged header keeps its timestamp, so nothing that includes it rebuilds.
  if os.path.isfile(output):
    with open(output, 'r', encoding='utf-8') as f:
      if f.read() == text:
        return

  with open(output, 'w', encoding='utf-8', newline='\n') as f:
    f.write(text)


def write_depfile(depfile, output, source_root):
  sources = []
  for directory, _, files in os.walk(source_root):
    for file in files:
      if file.endswith(('.hlsl', '.h')):
        sources.append(os.path.join(directory, file).replace('\\', '/').replace(' ', '\\ '))

  with open(depfile, 'w', encoding='utf-8', newline='\n') as f:
    f.write(output.replace('\\', '/').replace(' ', '\\ ') + ': ' + ' \\\n  '.join(sorted(sources)) + '\n')


def main():
  parser = argparse.ArgumentParser(description='Compiles the D3D9 replacement pixel shaders into a C++ header.')
  parser.add_argument('--input', required=True, help='Folder of <name>_0x<CRC32>.ps_3_0.hlsl shaders')
  parser.add_argument('--source-root', required=True, help='Root of the shader sources, for the depfile')
  parser.add_argument('--output', required=True, help='Header to write')
  parser.add_argument('--depfile', help='Depfile to write')
  args = parser.parse_args()

  if sys.platform != 'win32':
    sys.exit('The D3D9 replacement shaders compile with d3dcompiler_47, which needs Windows.')

  compiler = Compiler()
  shaders = [(crc, name, path, compiler.compile(path)) for crc, name, path in find_shaders(args.input)]

  if not shaders:
    sys.exit(f'No shaders found in {args.input}.')

  write_header(args.output, shaders)

  if args.depfile:
    write_depfile(args.depfile, args.output, args.source_root)


if __name__ == '__main__':
  main()
