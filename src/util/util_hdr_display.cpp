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
#include "util_hdr_display.h"

#include <cstring>
#include <vector>

#include <dxgi1_6.h>

#include "./com/com_pointer.h"

namespace dxvk {

  namespace {

    // DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2 is only declared for NTDDI_WIN11_GA and newer SDKs,
    // so its type and layout are repeated here. Windows before 11 24H2 rejects the query.
    constexpr DISPLAYCONFIG_DEVICE_INFO_TYPE kGetAdvancedColorInfo2 = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(15);
    constexpr UINT32 kAdvancedColorModeHdr = 2;

    struct AdvancedColorInfo2 {
      DISPLAYCONFIG_DEVICE_INFO_HEADER header;
      union {
        struct {
          UINT32 advancedColorSupported : 1;
          UINT32 advancedColorActive : 1;
          UINT32 reserved1 : 1;
          UINT32 advancedColorLimitedByPolicy : 1;
          UINT32 highDynamicRangeSupported : 1;
          UINT32 highDynamicRangeUserEnabled : 1;
          UINT32 wideColorSupported : 1;
          UINT32 wideColorUserEnabled : 1;
          UINT32 reserved : 24;
        } bits;
        UINT32 value;
      };
      DISPLAYCONFIG_COLOR_ENCODING colorEncoding;
      UINT32 bitsPerColorChannel;
      UINT32 activeColorMode;
    };

    using PFN_CreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);

    // The runtime's folder can hold another dxgi.dll, so the system one is loaded explicitly.
    PFN_CreateDXGIFactory1 loadCreateDxgiFactory1() {
      static const PFN_CreateDXGIFactory1 s_proc = [] {
        const HMODULE module = ::LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);

        return module != nullptr
          ? reinterpret_cast<PFN_CreateDXGIFactory1>(::GetProcAddress(module, "CreateDXGIFactory1"))
          : nullptr;
      }();

      return s_proc;
    }

    dxvk::mutex s_factoryMutex;
    // The factory is deliberately never released at exit, when dxgi.dll may already be shutting down.
    IDXGIFactory1* s_factory = nullptr;

    // A factory goes stale when the outputs change, which includes HDR being turned on or off.
    Com<IDXGIFactory1> currentFactory() {
      std::lock_guard<dxvk::mutex> lock(s_factoryMutex);

      if (s_factory != nullptr && s_factory->IsCurrent()) {
        return s_factory;
      }

      if (s_factory != nullptr) {
        s_factory->Release();
        s_factory = nullptr;
      }

      const PFN_CreateDXGIFactory1 createFactory = loadCreateDxgiFactory1();

      if (createFactory == nullptr ||
          FAILED(createFactory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&s_factory)))) {
        s_factory = nullptr;
        return nullptr;
      }

      return s_factory;
    }

    bool queryOutputDesc(HMONITOR monitor, DXGI_OUTPUT_DESC1& desc) {
      const Com<IDXGIFactory1> factory = currentFactory();

      if (factory == nullptr) {
        return false;
      }

      Com<IDXGIAdapter1> adapter;

      for (UINT adapterIndex = 0; SUCCEEDED(factory->EnumAdapters1(adapterIndex, &adapter)); adapterIndex++) {
        Com<IDXGIOutput> output;

        for (UINT outputIndex = 0; SUCCEEDED(adapter->EnumOutputs(outputIndex, &output)); outputIndex++) {
          Com<IDXGIOutput6> output6;

          if (SUCCEEDED(output->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&output6))) &&
              SUCCEEDED(output6->GetDesc1(&desc)) && desc.Monitor == monitor) {
            return true;
          }

          output = nullptr;
        }

        adapter = nullptr;
      }

      return false;
    }

    bool findDisplayPath(HMONITOR monitor, DISPLAYCONFIG_PATH_INFO& result) {
      MONITORINFOEXW monitorInfo = { };
      monitorInfo.cbSize = sizeof(monitorInfo);

      if (!::GetMonitorInfoW(monitor, reinterpret_cast<MONITORINFO*>(&monitorInfo))) {
        return false;
      }

      std::vector<DISPLAYCONFIG_PATH_INFO> paths;
      std::vector<DISPLAYCONFIG_MODE_INFO> modes;
      LONG status = ERROR_INSUFFICIENT_BUFFER;

      // The configuration can change between the size query and the query itself.
      while (status == ERROR_INSUFFICIENT_BUFFER) {
        UINT32 pathCount = 0;
        UINT32 modeCount = 0;

        if (::GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) != ERROR_SUCCESS) {
          return false;
        }

        paths.resize(pathCount);
        modes.resize(modeCount);
        status = ::QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(), &modeCount, modes.data(), nullptr);
        paths.resize(pathCount);
      }

      if (status != ERROR_SUCCESS) {
        return false;
      }

      for (const DISPLAYCONFIG_PATH_INFO& path : paths) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME sourceName = { };
        sourceName.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        sourceName.header.size = sizeof(sourceName);
        sourceName.header.adapterId = path.sourceInfo.adapterId;
        sourceName.header.id = path.sourceInfo.id;

        if (::DisplayConfigGetDeviceInfo(&sourceName.header) == ERROR_SUCCESS &&
            std::wcscmp(sourceName.viewGdiDeviceName, monitorInfo.szDevice) == 0) {
          result = path;
          return true;
        }
      }

      return false;
    }

    // Fills hdrSupported and sdrWhiteNits, and returns whether the display configuration reports HDR as active.
    bool queryAdvancedColor(const DISPLAYCONFIG_PATH_INFO& path, HdrDisplayInfo& info) {
      bool configActive = false;

      AdvancedColorInfo2 colorInfo2 = { };
      colorInfo2.header.type = kGetAdvancedColorInfo2;
      colorInfo2.header.size = sizeof(colorInfo2);
      colorInfo2.header.adapterId = path.targetInfo.adapterId;
      colorInfo2.header.id = path.targetInfo.id;

      if (::DisplayConfigGetDeviceInfo(&colorInfo2.header) == ERROR_SUCCESS) {
        info.hdrSupported = colorInfo2.bits.highDynamicRangeSupported;
        configActive = colorInfo2.activeColorMode == kAdvancedColorModeHdr;
      } else {
        // Before Windows 11 24H2, advanced color on a display that is not limited to wide color means HDR.
        DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO colorInfo = { };
        colorInfo.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
        colorInfo.header.size = sizeof(colorInfo);
        colorInfo.header.adapterId = path.targetInfo.adapterId;
        colorInfo.header.id = path.targetInfo.id;

        if (::DisplayConfigGetDeviceInfo(&colorInfo.header) == ERROR_SUCCESS) {
          info.hdrSupported = colorInfo.advancedColorSupported && !colorInfo.wideColorEnforced;
          configActive = colorInfo.advancedColorEnabled && !colorInfo.wideColorEnforced;
        }
      }

      DISPLAYCONFIG_SDR_WHITE_LEVEL whiteLevel = { };
      whiteLevel.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
      whiteLevel.header.size = sizeof(whiteLevel);
      whiteLevel.header.adapterId = path.targetInfo.adapterId;
      whiteLevel.header.id = path.targetInfo.id;

      // The level is a multiple of 80 nits in thousandths.
      if (::DisplayConfigGetDeviceInfo(&whiteLevel.header) == ERROR_SUCCESS) {
        info.sdrWhiteNits = float(whiteLevel.SDRWhiteLevel) / 1000.0f * 80.0f;
      }

      return configActive;
    }

  }

  bool HdrDisplayInfo::operator==(const HdrDisplayInfo& other) const {
    return monitor == other.monitor
        && valid == other.valid
        && hdrSupported == other.hdrSupported
        && hdrActive == other.hdrActive
        && maxLuminance == other.maxLuminance
        && minLuminance == other.minLuminance
        && maxFullFrameLuminance == other.maxFullFrameLuminance
        && sdrWhiteNits == other.sdrWhiteNits
        && std::memcmp(redPrimary, other.redPrimary, sizeof(redPrimary)) == 0
        && std::memcmp(greenPrimary, other.greenPrimary, sizeof(greenPrimary)) == 0
        && std::memcmp(bluePrimary, other.bluePrimary, sizeof(bluePrimary)) == 0
        && std::memcmp(whitePoint, other.whitePoint, sizeof(whitePoint)) == 0;
  }

  HdrDisplayInfo queryHdrDisplay(HMONITOR monitor) {
    HdrDisplayInfo info;
    info.monitor = monitor;

    if (monitor == nullptr) {
      return info;
    }

    DXGI_OUTPUT_DESC1 desc = { };

    if (!queryOutputDesc(monitor, desc)) {
      return info;
    }

    info.valid = true;
    info.maxLuminance = desc.MaxLuminance;
    info.minLuminance = desc.MinLuminance;
    info.maxFullFrameLuminance = desc.MaxFullFrameLuminance;
    info.redPrimary[0] = desc.RedPrimary[0];
    info.redPrimary[1] = desc.RedPrimary[1];
    info.greenPrimary[0] = desc.GreenPrimary[0];
    info.greenPrimary[1] = desc.GreenPrimary[1];
    info.bluePrimary[0] = desc.BluePrimary[0];
    info.bluePrimary[1] = desc.BluePrimary[1];
    info.whitePoint[0] = desc.WhitePoint[0];
    info.whitePoint[1] = desc.WhitePoint[1];

    // DXGI reports the PQ color space while Windows composes the display in HDR.
    // When the display configuration describes the display too, it has to agree.
    const bool dxgiActive = desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    bool configActive = dxgiActive;

    DISPLAYCONFIG_PATH_INFO path = { };

    if (findDisplayPath(monitor, path)) {
      configActive = queryAdvancedColor(path, info);
    }

    info.hdrActive = dxgiActive && configActive;
    info.hdrSupported = info.hdrSupported || info.hdrActive;

    if (!info.hdrActive) {
      info.sdrWhiteNits = 0.0f;
    }

    return info;
  }

  bool isHdrDisplayStateCurrent() {
    std::lock_guard<dxvk::mutex> lock(s_factoryMutex);
    return s_factory != nullptr && s_factory->IsCurrent();
  }

  HdrDisplayInfo HdrDisplayCache::get(HWND window, bool forceRefresh) {
    const HMONITOR monitor = window != nullptr
      ? ::MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST)
      : ::MonitorFromPoint({ 0, 0 }, MONITOR_DEFAULTTOPRIMARY);

    std::lock_guard<dxvk::mutex> lock(m_mutex);

    const auto now = std::chrono::steady_clock::now();
    const bool stale = !m_queried || monitor != m_info.monitor || !isHdrDisplayStateCurrent() ||
                       now - m_lastQuery >= m_interval;

    if (forceRefresh || stale) {
      m_info = queryHdrDisplay(monitor);
      m_lastQuery = now;
      m_queried = true;
    }

    return m_info;
  }

  HdrDisplayInfo HdrDisplayCache::last() const {
    std::lock_guard<dxvk::mutex> lock(m_mutex);
    return m_info;
  }

}
