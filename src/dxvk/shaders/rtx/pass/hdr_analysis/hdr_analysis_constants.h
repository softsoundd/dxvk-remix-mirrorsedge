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

// These constants are shared by the HDR analysis shaders, the runtime and its unit tests.
// See documentation/Hdr.md, "Analysis".

// The matrices list their rows. They follow from the BT.709, DCI-P3 and BT.2020 primaries with D65 white,
// and the unit tests derive them again from those primaries.
#define HDR_ANALYSIS_BT709_TO_XYZ \
  0.4123908f, 0.3575843f, 0.1804808f, \
  0.2126390f, 0.7151687f, 0.0721923f, \
  0.0193308f, 0.1191948f, 0.9505322f

#define HDR_ANALYSIS_BT2020_TO_XYZ \
  0.6369580f, 0.1446169f, 0.1688810f, \
  0.2627002f, 0.6779981f, 0.0593017f, \
  0.0000000f, 0.0280727f, 1.0609851f

#define HDR_ANALYSIS_XYZ_TO_BT709 \
   3.2409699f, -1.5373832f, -0.4986108f, \
  -0.9692436f,  1.8759675f,  0.0415551f, \
   0.0556301f, -0.2039770f,  1.0569715f

#define HDR_ANALYSIS_BT2020_TO_BT709 \
   1.6604910f, -0.5876411f, -0.0728499f, \
  -0.1245505f,  1.1328999f, -0.0083494f, \
  -0.0181508f, -0.1005789f,  1.1187297f

#define HDR_ANALYSIS_BT2020_TO_DCI_P3 \
   1.3435783f, -0.2821797f, -0.0613986f, \
  -0.0652975f,  1.0757879f, -0.0104905f, \
   0.0028218f, -0.0195985f,  1.0167767f

// Holds the CIE 1931 2-degree standard observer's chromaticities of monochromatic light,
// as x and y pairs from 380 to 700 nm in 5 nm steps.
// The line of purples closes the locus from its last point back to its first.
#define HDR_ANALYSIS_SPECTRAL_LOCUS_COUNT 65
#define HDR_ANALYSIS_SPECTRAL_LOCUS_XY \
  0.1741f, 0.0050f, 0.1740f, 0.0050f, 0.1738f, 0.0049f, 0.1736f, 0.0049f, 0.1733f, 0.0048f, \
  0.1730f, 0.0048f, 0.1726f, 0.0048f, 0.1721f, 0.0048f, 0.1714f, 0.0051f, 0.1703f, 0.0058f, \
  0.1689f, 0.0069f, 0.1669f, 0.0086f, 0.1644f, 0.0109f, 0.1611f, 0.0138f, 0.1566f, 0.0177f, \
  0.1510f, 0.0227f, 0.1440f, 0.0297f, 0.1355f, 0.0399f, 0.1241f, 0.0578f, 0.1096f, 0.0868f, \
  0.0913f, 0.1327f, 0.0687f, 0.2007f, 0.0454f, 0.2950f, 0.0235f, 0.4127f, 0.0082f, 0.5384f, \
  0.0039f, 0.6548f, 0.0139f, 0.7502f, 0.0389f, 0.8120f, 0.0743f, 0.8338f, 0.1142f, 0.8262f, \
  0.1547f, 0.8059f, 0.1929f, 0.7816f, 0.2296f, 0.7543f, 0.2658f, 0.7243f, 0.3016f, 0.6923f, \
  0.3373f, 0.6589f, 0.3731f, 0.6245f, 0.4087f, 0.5896f, 0.4441f, 0.5547f, 0.4788f, 0.5202f, \
  0.5125f, 0.4866f, 0.5448f, 0.4544f, 0.5752f, 0.4242f, 0.6029f, 0.3965f, 0.6270f, 0.3725f, \
  0.6482f, 0.3514f, 0.6658f, 0.3340f, 0.6801f, 0.3197f, 0.6915f, 0.3083f, 0.7006f, 0.2993f, \
  0.7079f, 0.2920f, 0.7140f, 0.2859f, 0.7190f, 0.2809f, 0.7230f, 0.2770f, 0.7260f, 0.2740f, \
  0.7283f, 0.2717f, 0.7300f, 0.2700f, 0.7311f, 0.2689f, 0.7320f, 0.2680f, 0.7327f, 0.2673f, \
  0.7334f, 0.2666f, 0.7340f, 0.2660f, 0.7344f, 0.2656f, 0.7346f, 0.2654f, 0.7347f, 0.2653f

// These name the narrowest gamut that holds a colour.
#define HDR_ANALYSIS_GAMUT_BT709  0
#define HDR_ANALYSIS_GAMUT_DCI_P3 1
#define HDR_ANALYSIS_GAMUT_BT2020 2

// A colour is inside a gamut when none of its channels there falls below this fraction of its largest channel.
// That keeps the rounding of colours on a gamut's edge from moving them out of it.
#define HDR_ANALYSIS_GAMUT_TOLERANCE 0.0001f

// These are the heatmap's colours in BT.709, at its levels from the first to the top.
// Below the first level the heatmap is grey, and above the top it is white.
#define HDR_ANALYSIS_HEATMAP_COLOUR_0 0.0f, 0.35f, 1.0f
#define HDR_ANALYSIS_HEATMAP_COLOUR_1 0.0f, 0.9f, 0.9f
#define HDR_ANALYSIS_HEATMAP_COLOUR_2 0.0f, 0.85f, 0.0f
#define HDR_ANALYSIS_HEATMAP_COLOUR_3 1.0f, 0.85f, 0.0f
#define HDR_ANALYSIS_HEATMAP_COLOUR_TOP 1.0f, 0.0f, 0.0f
#define HDR_ANALYSIS_HEATMAP_COLOUR_ABOVE 1.0f, 1.0f, 1.0f

// Marks pixels the encode pass clamps at the peak, or that an SDR swap chain clips.
#define HDR_ANALYSIS_COLOUR_CLIPPED 1.0f, 0.0f, 1.0f

// These are the gamut map's colours in BT.709 for colours outside BT.709. BT.709 colours show their luminance in grey.
#define HDR_ANALYSIS_GAMUT_MAP_COLOUR_DCI_P3 1.0f, 0.6f, 0.0f
#define HDR_ANALYSIS_GAMUT_MAP_COLOUR_BT2020 0.65f, 0.25f, 1.0f
// The gamut map's grey reaches white at this luminance, in nits.
#define HDR_ANALYSIS_GAMUT_MAP_WHITE_NITS 203.0f
