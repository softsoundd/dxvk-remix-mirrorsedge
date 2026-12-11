/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#pragma once

#include <cstdint>
#include <windows.h>

extern void DInputHookAttach();
extern void DInputHookDetach();
extern void DInputSetDefaultWindow(HWND hwnd);

extern void InputWinHooksReattach();

namespace DI {
  
enum DeviceType {
  Mouse    = 0,
  Keyboard = 1,
  kNumDeviceTypes
};

enum ForwardPolicy {
  Never           = 0,
  RemixUIInactive = 1,
  RemixUIActive   = 2,
  Always          = 3,
  kNumForwardPolicies
};

extern void unsetCooperativeLevel();
extern void resetCooperativeLevel();

// Seed the cursor echoed to the game while Remix UI is open, and hand the OS cursor back on close.
extern void onRemixUIActivated();
extern void onRemixUIDeactivated();

// Holds when the game last read the mouse, and the read before that, as QPC ticks.
// Frame Warp turns the frame by the mouse movement that came after the read the frame was drawn from.
// Zero stands for no read yet, and for a read the Remix menu emptied.
struct MouseReadTimes {
  int64_t latest = 0;
  int64_t previous = 0;
};

extern MouseReadTimes getMouseReadTimes();

}
