/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

#include "rtx_common_object.h"
#include "rtx_option.h"
#include "../util/config/config.h"

namespace dxvk {

  class RtxOptionLayer;

  // The bridge identifies the current map in Mirror's Edge. Its option layer takes priority over rtx.conf.
  // See the Per-map settings section of documentation/UE3Compatibility.md.
  class Ue3MapSettings : public CommonDeviceObject {
  public:
    RTX_OPTION("rtx.d3d9", bool, ue3MapSettings, true,
               "Applies a separate settings file for each map in Mirror's Edge while UE3 mode is enabled. "
               "Values in the map file override rtx.conf until the map unloads.");
    RTX_OPTION("rtx.d3d9", std::string, ue3MapSettingsDirectory, "rtx-remix/maps",
               "Sets the folder for Mirror's Edge map files relative to the game's working directory. "
               "Each file uses the lowercase map name, such as edge_p.conf for the Prologue. "
               "Save your map edits first. Changing folders discards unsaved changes to all maps.");

    explicit Ue3MapSettings(DxvkDevice* device);
    ~Ue3MapSettings();

    // Runs on the CS thread before the option layers are applied at the end of each frame.
    void onFrameEnd();

    // Returns the current map's layer while editing its settings.
    // Returns null when edits go to rtx.conf.
    const RtxOptionLayer* getEditLayer() const;

    // Returns an empty path when no map file applies.
    std::string getActiveFilePath() const;

    void showImguiSettings();

  private:
    void leaveMap();
    void enterMap(bool editing);
    void releaseLayers();

    std::atomic<bool> m_editRequested { false };

    // The CS thread switches maps while the ImGui thread reads the active layer.
    mutable std::mutex m_mutex;
    std::string m_map;
    std::string m_directory;
    RtxOptionLayer* m_layer = nullptr;
    bool m_fileExists = false;
    bool m_editing = false;

    // Keep inactive layers alive so pointers held by the ImGui thread remain valid.
    std::unordered_map<std::string, RtxOptionLayer*> m_layers;

    // Disabling a layer clears its values. Restore unsaved edits when the map reloads.
    std::unordered_map<std::string, Config> m_unsavedValues;
  };

}
