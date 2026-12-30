# NVIDIA Reflex Frame Warp

Frame Warp turns each finished frame to where the mouse points just before the frame is shown, so camera turns reach the screen sooner than the game can draw them. Remix runs NVIDIA's own Frame Warp runtime, `nvngx_latewarp.dll`, through NGX on Vulkan. NVIDIA does not distribute that runtime on its own yet, so you supply your own copy.

Frame Warp only speeds up camera turns. For movement keys and mouse buttons, the bridge has a separate [late input option](LateInput.md). You can run either feature on its own or both together.

## Using Frame Warp

### Requirements

- An NVIDIA GPU and driver that NGX reports as supporting Frame Warp. It was tested on an RTX 4090.
- A game that runs through the Remix bridge and reads the mouse with DirectInput, such as Mirror's Edge. See [Limitations](#limitations).
- NVIDIA's Frame Warp runtime, `nvngx_latewarp.dll`, as described below.

### Adding nvngx_latewarp.dll

Copy `nvngx_latewarp.dll` into the folder that holds the Remix runtime, next to `d3d9.dll` and `nvngx_dlss.dll`. For a game that runs through the bridge, that is the `.trex` folder. The runtime is NVIDIA's, so this repository does not include it.

Remix was tested with version 310.7.0.0, signed by NVIDIA Corporation. Other versions may not behave the same. To check a copy:

```powershell
(Get-Item nvngx_latewarp.dll).VersionInfo.FileVersion
Get-AuthenticodeSignature nvngx_latewarp.dll
```

### Turning it on

In the Remix menu, Frame Warp is on the General tab, under Latency Reduction Settings, as "NVIDIA Reflex Frame Warp". The developer menu has the same checkbox on the Rendering tab, under General, with Frame Warp's status and its other settings below it. In `rtx.conf`, set:

```
rtx.frameWarp.enable = True
```

In the developer menu, the status line under the checkbox says what Frame Warp is doing. The line below it [estimates the latency saving](#reading-the-latency-stats). When the checkbox is greyed out, the developer menu gives the reason below it, such as the runtime not being found or NGX not supporting the feature.

Frame Warp keeps Reflex on, as NVIDIA's own integration of it does. Turning Frame Warp on in the menu sets Reflex to Enabled if it was Disabled, and the Reflex setting is greyed out while Frame Warp is on. If Reflex is set to Disabled some other way, such as in `rtx.conf` or by the DLSS preset Off, it runs as Enabled while Frame Warp is on. Frame Warp only makes up for the delay of camera turns, and Reflex still shortens the delay of everything else. Reflex also keeps each frame younger when it is shown, so the warps are smaller.

Frame Warp does not run with DLSS Frame Generation or AMD FSR Frame Generation. While either is on, Frame Warp stays off and its status says so.

### What to expect

For the first seconds of turning, the status reads "learning how the mouse turns the camera". Remix works out how far one mouse count turns the camera, and the warp starts once its predictions hold. After a change to the game's mouse sensitivity, it learns the new ratio within a few seconds of turning. While the camera does not follow the mouse, as in a menu or a cutscene, the warp stops and the status reads "waiting for the camera to follow the mouse".

Mirror's Edge turns the camera sideways 0.4 times as far once it is pitched more than 63° up or down. Remix measures the mouse separately past that pitch, so the warp carries on across it. The first time you turn while looking that far up or down, the sideways warp pauses for about a quarter of a second while Remix takes the second measure. With the Uniform Sensitivity patch of [Mirror's Edge Tweaks](https://github.com/softsoundd/MirrorsEdgeTweaks), the two measures come out equal.

A turn reveals a strip at the edge of the screen that the frame never drew. NVIDIA's runtime fills it from the frame as it was drawn, which shows as a dithered seam on the side you turn toward. The strip is wider for faster turns and lower frame rates. Input Delay narrows it, for less of a latency gain. To see how much of each frame is filled this way, turn on "Show Unrendered Areas in White" under Frame Warp Diagnostics, which paints the filled pixels white.

The game's HUD stays where it was drawn. So do the first person arms and legs, while "Keep First Person Meshes Still" is on, and the sniper scope, while the view through it turns. With HDR output, the warped frame keeps the highlights brighter than the game's white.

### More camera updates at 62 FPS

With one update per frame, moving the mouse just after a warp means waiting for the next game frame to see the turn. Extra updates give Remix more chances to show that turn. Each time, it reads the mouse again and turns the original scene to match. A steady pan can also look smoother on a high refresh rate display.

The game's frame cap stays at 62 FPS. If you turn while strafing, the view can rotate between frames, but your position and the positions of other objects still change once per game tick.

| Camera updates per frame | Maximum views per second at 62 FPS | Time between evenly spaced updates |
|---:|---:|---:|
| 1 (default) | 62 | 16.1 ms |
| 2 | 124 | 8.1 ms |
| 3 | 186 | 5.4 ms |
| 4 | 248 | 4.0 ms |

These intervals describe how often the camera can update. The total time from moving the mouse to seeing the turn also depends on GPU work and when the display shows the result. Remix can skip extra views when the frame takes too long.

In the developer menu, open **Rendering > General > NVIDIA Reflex Frame Warp** and set **Camera Updates per Frame (62 FPS)**. Try 2 on a 120 Hz display or 4 on a 240 Hz display. To request four updates in `rtx.conf`, use these settings.

```ini
rtx.frameWarp.enable = True
rtx.frameWarp.cameraUpdatesPerFrame = 4
```

Keep the game's 62 FPS cap. Turn off V-Sync, frame generation, the DXVK frame limiter and present throttling. Try a smooth pan, then a fast turn. More updates cost GPU time and can widen the strip that Frame Warp fills at the screen edge. Lower the count if the game starts missing its cap or the edges become distracting. Set it to 1 to keep Frame Warp on with a single update.

If extra views don't appear, check that **Follow the Mouse** and **Read the Mouse at the GPU** are on under **Frame Warp Diagnostics**. Extra views require immediate presentation, a mouse track from the bridge and game mouse reads 14 to 18 ms apart. They pause during camera cuts, while Remix learns how the mouse turns the camera, and while the NGX debug view or HDR analysis is on. The [frame log](#the-frame-log) records each extra view as a `repeat` row.

**Show Unrendered Areas in White** temporarily limits Frame Warp to one camera update per game frame. The diagnostic warps a second image to find the areas to paint white. Turn it off to resume the selected update count.

### Reading the latency stats

The developer menu and the Reflex Latency Stats window estimate how much newer the camera is when the GPU reaches the first warp. The tooltip compares the age of the game's mouse reading with the age of the one Frame Warp uses, averaged over about half a second. Extra updates can make turns feel quicker even if this number stays the same.

The estimate stops updating while the game reads no mouse input, such as on a loading screen or while the Remix menu has input. To watch it during play, open the Reflex Latency Stats window and press Alt + Backspace to pass input back to the game.

The PC latency in the NVIDIA app's statistics overlay (Alt + R) and the frame timings in Remix's Reflex Latency Stats cover the game's simulation and presentation. Frame Warp changes the camera after simulation, so these numbers can stay the same or rise slightly as the GPU does more work. See [PC latency](#pc-latency) for details.

### Example with one camera update

These measurements show how the timing of the mouse read and the Input Delay setting affect turns. The test used one camera update per frame in Mirror's Edge at 62 FPS, with Reflex on and an RTX 4090 at 3840×2160. It measured the time from an injected mouse movement to the first visible change over 120 movements, or 240 for the default setting. Results vary with the scene and hardware.

| Frame Warp | Mean | Median |
|---|---|---|
| Off | 15.0 ms | 15.0 ms |
| On, reading the mouse when the frame is recorded | 11.0 ms | 10.9 ms |
| On, reading the mouse when the GPU reaches the warp, the default | 9.5 ms | 10.1 ms |
| On, the default with an Input Delay of 5 ms | 14.5 ms | 14.7 ms |

At that resolution, the warp costs about 0.4 ms of GPU time a frame. Waiting for the late mouse read leaves the GPU idle for about 0.1 ms more. With HDR output, scaling the picture for the warp, as [How it works](#how-it-works) describes, adds about 0.13 ms. While the sniper scope is up, Remix also draws it three more times a frame and puts it back over the warped frame, as the same section describes.

Turns also step more evenly with Frame Warp on. The game draws each frame with the mouse reports it had taken by its read, and the time from that read to the screen varies a little from frame to frame, so the steps of a steady pan do too. The warp turns each frame to where the mouse is as the GPU reaches the warp, placed between its reports. In the same setup, over injected pans at 400 to 6000 counts a second from mice reporting 125 to 8000 times a second, the steps of a pan were uneven by 5.7% of a step with Frame Warp off and by 1.5% with it on, as a root mean square. [The frame log](#the-frame-log) holds what that is measured from.

### Options

These are in the developer menu, under Frame Warp's checkbox. The user menu has only the checkbox. [RtxOptions.md](../RtxOptions.md) lists every option with its default.

- `rtx.frameWarp.enable`, off by default, turns Frame Warp on.
- `rtx.frameWarp.cameraUpdatesPerFrame`, 1 by default, requests up to four [camera updates per game frame](#more-camera-updates-at-62-fps).
- `rtx.frameWarp.maskFirstPerson`, "Keep First Person Meshes Still", on by default, keeps the first person arms and legs where they were drawn.
- `rtx.frameWarp.inputDelayMs`, "Input Delay (ms)", 0 by default, aims the warp where the mouse pointed this many milliseconds ago. Each millisecond added is a millisecond of turning the warp no longer makes up, so warps get smaller and the edge strip narrower, and turns reach the screen that much later. Past the game's own delay, more changes nothing.

These are diagnostics, under Frame Warp Diagnostics.

- `rtx.frameWarp.lateCamera`, on by default, reads the mouse when the GPU reaches the warp. When off, the mouse is read when the frame's commands are recorded. See [The late camera](#the-late-camera).
- `rtx.frameWarp.followMouse`, on by default, turns the frame by the mouse. When off, only the debug turns apply.
- `rtx.frameWarp.resampleMouse`, on by default, places the mouse between its reports when the warp reads it. When off, the warp takes whole reports, and a steady turn steps unevenly by up to a report's worth.
- `rtx.frameWarp.debugYawDegrees` and `rtx.frameWarp.debugPitchDegrees`, 0 by default, add a fixed turn to every warp. They check the warp's direction, and that the HUD and the first person meshes stay where they were drawn.
- `rtx.frameWarp.debugShowUnrendered`, "Show Unrendered Areas in White", off by default, limits the camera to one update per game frame and marks the filled areas and the dither beside them in white. See [The unrendered areas](#the-unrendered-areas).
- `rtx.frameWarp.zUp`, on by default, makes Z the world's up axis, as in UE3 games. When off, Y is up.
- `rtx.frameWarp.steepPitchDegrees`, 63 by default, is the pitch, up or down, past which Remix keeps a second measure of how far a mouse count turns the camera sideways. Mirror's Edge needs 63. A game with no such change measures the same on both sides, and 0 keeps a single measure.
- `rtx.frameWarp.logFrames`, off by default, writes `frame_warp.csv` to the log folder. See [The frame log](#the-frame-log).

About every ten seconds the log gives the mouse reports and where they came from, which read the frames are drawn from and how the votes stand, and each measure's degrees a count and its trust. The menu names the gate watchdog once it has fired.

### Limitations

- Only turns made with the mouse are warped. Movement, turns made with a gamepad or keys, and camera motion the game animates, such as head bob, show up when the game draws them.
- The bridge client times the game's DirectInput mouse reads. A game that reads the mouse another way, or a 64-bit game that runs without the bridge, reports no reads. Frame Warp then has nothing to follow, and it stays at "learning".
- The bridge client follows the mouse where DirectInput reads its raw input, in the game's process. For a game whose mouse input does not pass that way, Remix follows the mouse through the window that takes the Remix menu's input, which needs `rtx.useNewGuiInputMethod`, on by default. Windows 11 hands that window the mouse in batches 8 ms apart, so Remix can only estimate the counts the game had taken by each read, and a turn then steps about as unevenly as it does with Frame Warp off.
- Remix assumes that each mouse count turns the camera by the same angle, apart from the change at `rtx.frameWarp.steepPitchDegrees`. Mouse smoothing or acceleration in the game breaks that. So do moments when the game moves the camera itself, such as cutscenes, menus and moves that limit where you can look. Remix stops warping an axis while its predictions miss, and starts again once they hold.
- Mirror's Edge also changes the angle while the walk key is held and while a weapon is zoomed. The warp pauses for about a quarter of a second of turning after either starts or ends, while Remix learns the new ratio.
- Where an overlay listed in `rtx.d3d9.deferredUiPixelShaders` does more than scale the scene, as a color key does, the scene behind it does not turn.

## How it works

This part describes the implementation, for anyone changing it.

Frame Warp is NGX feature 15. Its runtime has a Vulkan path: it exports `NVSDK_NGX_VULKAN_*` functions and launches its kernels through `VK_NVX_binary_import`. `RtxFrameWarp` creates the feature on the NGX context that Remix already has for DLSS. `NGXContext::checkLatewarpSupport` looks for `nvngx_latewarp.dll` next to the runtime and asks NGX for the feature's requirements. `NGXLatewarpContext` sets the feature's parameters and evaluates it.

`D3D9Rtx::EndFrame` queues the first warp after Remix has finished drawing the frame and before the present. [Extra presentations](#pacing-extra-presentations) reuse the same scene with a fresh camera. Each warp uses these inputs.

- The HUD-less color. This is a copy of the back buffer, taken after the game's scene reaches it and before the game draws its UI over it. DLSS Frame Generation in the NGX passthrough uses the same copy. The overlays listed in `rtx.d3d9.deferredUiPixelShaders`, such as Mirror's Edge's sniper scope, are drawn after the copy, so the warp holds them still with the UI.
- The back buffer with the UI, and a UI alpha that `frame_warp_ui_alpha.comp.slang` makes by comparing the two copies. A pixel that changed by more than half an 8-bit step in any channel is UI. With both, the runtime warps only the HUD-less color and puts the UI back where it was drawn: `out = backbuffer(dst) + (hudless(src) - hudless(dst)) * (1 - uiAlpha(dst))`.
- The depth and the first person mask, at render resolution, from the NGX passthrough's motion vector pass. The mask is the runtime's no-warp mask, so the pixels it covers stay where they were drawn.
- The camera the frame was drawn with, and the target camera, which is the same camera turned by the mouse. [Following the mouse](#following-the-mouse) and [The late camera](#the-late-camera) describe how the target is found, and when.

An overlay drawn after the HUD-less copy can scale the scene rather than cover it. Mirror's Edge's sniper scope multiplies the scene by a falloff that fades out toward the edge of its lens, and by a constant of the material. By the test above, every pixel it changed would be UI and stay put, and only the pixels it left as they were would turn, which shows as a ring. So while Frame Warp is active, `D3D9Rtx::replayNgxDeferredOverlays` also draws the overlays over a white, a grey (128 of 255) and a black picture, in 10-bit textures. The black one gives each pixel an offset. The white one less the black one gives a multiplier, and so does the grey one less the black one, divided by the grey. The grey stays clear of the scope's clamp at 1 for a multiplier up to 2. The white one comes closer for an overlay that darkens dark colors more than bright ones, as the level's fade from black does. Each pixel takes whichever multiplier comes closer. Where the back buffer equals `offset + multiplier * hudless`, clamped at 1 for an 8-bit back buffer, the runtime is given the HUD-less color for the back buffer as well, with no UI there, so it turns the scene alone. `frame_warp_overlay_compose.comp.slang` then gives such a pixel `offset + multiplier * warped`, so the scene turns behind the scope while the scope stays put. A pixel the overlays do not explain this way, such as UI drawn over them, is held as UI and gets the back buffer's pixel back. So is a pixel where the overlays scale the three channels differently. The UI alpha alone cannot do this, because the runtime blends by `1 - uiAlpha`, which never brightens.

The runtime writes a storage image in the back buffer's format, or in RGBA16F when that format cannot be a storage image. Remix copies the first result back into the back buffer and presents any later results directly from the storage image.

With the back buffer among its inputs, as Remix gives it, the runtime clamps every pixel it moves to the range 0 to 1. With HDR output, the back buffer holds the picture in 16-bit float with the game's white at 1 and the highlights above it, so the clamp would hold every highlight at the game's white. For a back buffer in a float format, `frame_warp_scale.comp.slang` divides both copies by 16 before the warp, after the UI alpha is made, and multiplies the warped frame by 16 after it. A power of two scales a float exactly. With 16, a highlight stays below 1 up to about 35,000 nits, even at the lowest game white of 80 nits.

The runtime reads each frame's turn from `Latewarp.MatrixBuffer` as the GPU runs the warp, as NVIDIA's own integration has it. The buffer holds M, which takes the clip space of the camera the frame is turned to into that of the camera it was drawn with, and then the inverse of M: 128 bytes in all. `frameWarp::writeTurnMatrices` writes it from the two cameras, which `frameWarp::CameraData` holds in the order of Streamline's `sl::ReflexCameraData`. A turn that is not finite or has no inverse is written as none. The runtime does the same with a turn that is not finite when it is handed the cameras directly. NGX takes its matrices as Direct3D does, row-major and multiplying row vectors. Remix's matrices are column-major and multiply column vectors, which gives the same layout in memory, so they are copied as they are.

Remix also passes the frame's sub-pixel jitter, as DLSS gets it, and the Reflex frame ID as `Latewarp.FrameID`. The depth and the first person mask are drawn with the jitter, and while the jitter is not zero the runtime samples the no-warp mask more widely.

### Following the mouse

Remix knows the camera that each frame was drawn with, but not the game's input. It works out the target camera from the mouse itself.

1. The bridge client follows the mouse in the game's own process, in `di_hook.cpp`. DirectInput reads the mouse's raw input on a thread of its own, through `GetRawInputData`, which the client hooks. The client stamps each report with the performance counter and adds the mouse's cumulative counts to a track, in memory it shares with the bridge server. The runtime's own process cannot follow the mouse this closely. It is in the background, and Windows 11 hands a background process the mouse's raw input in batches 8 ms apart, whatever the mouse's report rate.
2. The client also hooks the game's DirectInput reads, and works out which reports the game had taken by each. Those are the reports its reads took out of DirectInput, and the reports DirectInput never passed on to it, as when its buffer overflowed. A report less than 0.2 ms old that a read did not take is still on its way into DirectInput's buffer, and belongs to the game's next read. Reads less than 1 ms apart count as one.
3. Each Present carries the game's latest read and the one before it to the server, each with its time and the track's counts at it. The server passes them to the runtime through `remixinternal_SetFrameWarpMouseReadCounts`, and hands it a function that reads the track through `remixinternal_SetFrameWarpMouseTrack`. `RtxFrameWarpMouse` keeps the runtime's history of the mouse, about two seconds of reports, and takes in the track's new ones right before each use.
4. While the track holds no reports, because the game's mouse input does not pass the client's hook, the server passes the times of the reads alone, through `remixinternal_SetFrameWarpMouseReads`. The history is then fed by the overlay window that takes the Remix menu's input, through `RtxFrameWarp::recordRawInput`. That window is handed the mouse in batches, and the game's process had every report by its read, so the counts at a read are where the history places the mouse at the read's time, as steps 12 to 14 describe. A process can register only one window for the mouse's raw input, and a second registration would take the mouse away from the menu, so Frame Warp shares the overlay's. The overlay's message loop passes each report on as soon as it retrieves it, because its own work on a message takes long enough to make the report's time late.
5. Between two frames, the camera's heading about the world's up axis and its pitch changed by some angle, and the game took some number of counts between the reads the two frames were drawn from. Each pair of frames therefore measures the angle per count on each axis.
6. The heading is read from the view direction. Once the earlier frame of the pair is pitched 60° or more, it is read from the camera's right axis, which stays level while the camera does not roll. The view direction's level part shrinks toward straight up and down, where the rounding in the captured camera turns its heading to noise, and at the game's pitch limits it has none left. A roll that changes while the camera is that steep reads as a turn of the right axis, which is why the view direction is used below 60°.
7. A frame adds its ratio to a window of the last 15 when the mouse moved at least 6 counts and the camera turned at least 0.0001 radians. Once the window holds 8 ratios and 60% of them agree within 15% of their median, that median becomes the measure.
8. The pitch has one measure. The yaw has two, one on each side of `rtx.frameWarp.steepPitchDegrees`, because Mirror's Edge scales the yaw by 0.4 past 63° of pitch. The game takes that scale from the pitch it had before the tick, so a pair of frames goes to the side of its earlier frame's pitch. A pair whose earlier frame is within 1.5° of that pitch goes to neither side, because the camera's own animation hides which side the game was on. A side with no measure yet starts from the other side's, and earns its own trust.
9. Each frame with at least 2 counts tests the measure. The prediction holds when it misses the camera's actual turn by no more than 25% of the predicted turn plus 0.004 radians, which covers the game's own camera motion, such as head bob. A hit adds 1 to the measure's trust and a miss takes away 6, up to 24. The warp uses a measure only while its trust is at least 8. A measure therefore has to hold for a while before it is used, and a few misses turn it off, as in menus, cutscenes and moves that hold the camera.
10. A frame in which the camera did not move at all misses any predicted turn of 0.001 radians or more, so a paused game cannot keep a measure's trust under a slow mouse. Within 1° of straight up and down the pitch is not tested, because the game holds the camera at its pitch limit there.
11. The game may draw a frame from the latest read, or from the read before it when its renderer runs a frame behind its game thread, as with UE3's `OneFrameThreadLag`. Remix keeps a model for each case, and the frames vote between them. A frame votes for the model that foretold a turn when the other did not. It votes only when the camera turned at least 0.012 radians, the two predictions were at least that far apart, and the model that foretold the turn had the trust to be used. Remix warps from the latest read until the previous read leads by 16 votes, and goes back once that lead is gone. Neither lead counts past 16. The latest read is the default because a frame warped from the wrong read falls short with it, and overshoots with the previous read.
12. The warp turns the camera by each measure times the counts between the frame's read and the moment the warp reads the mouse. That moment falls anywhere between two reports, so whole reports would make a steady turn step unevenly, by up to a report's worth. The mouse is placed at that moment instead, by the hand's speed.
13. The hand's speed is the slope of a least squares line through the newest reports, which also evens out the whole counts each report is rounded to. The reports reach back at least 4 ms, and further until they hold 24 counts, for up to 48 ms. They do not reach back across a rest of the hand, which is a gap of more than 4 ms that is four times as long as the gaps after it. The line is held within 1 count of the newest report.
14. The mouse follows the line past its newest report until the next report is due. That is after the longest gap between the reports that gave the speed, because some mice hand their reports over in pairs or bursts, and a slow hand's counts come a poll sooner or later. A report that is due and does not come means the hand is stopping, and the mouse goes back to its newest report over two of the reports' mean intervals. With `rtx.frameWarp.resampleMouse` off, the warp takes the whole reports that had come.
15. The yaw takes the measure for the frame's own pitch. Within 1.5° of `rtx.frameWarp.steepPitchDegrees` it takes the smaller of the two, and none while either lacks trust, so that it cannot overshoot. The pitch stops 1° short of straight up and down, and is not warped past that.
16. The warp rejects a turn of more than 20° on either axis or a mouse read more than 200 ms old. The first update then shows the frame as drawn. A later update holds the last valid turn for that frame to avoid snapping back to the original camera.

Frames with a camera cut, and frames where the camera turned more than 30° since the previous frame, are left out of the measures.

### The frame log

With `rtx.frameWarp.logFrames` on, or with the environment variable `RTX_FRAME_WARP_LOG_FRAMES` set to 1, Remix writes `frame_warp.csv` to the log folder while the warp follows the mouse. The log shows how evenly each frame's turn follows the hand. Its times are QueryPerformanceCounter ticks, and its first line gives the counter's frequency. Each row starts with its kind.

- `mouse,ticks,x,y` is a report of the mouse, with the time it arrived and the cumulative counts after it.
- `frame,frame_id,reflex_frame_id,reads_counted,latest_read,latest_x,latest_y,previous_read,previous_x,previous_y,camera_cut,heading,right_heading,pitch,read_choice,heading_per_count,pitch_per_count` is a frame. It holds the game's latest read of the mouse when it presented the frame, and the read before it, each with its time and the counts the game had taken by it. `reads_counted` is 0 when the bridge gave the times alone. The camera's angles are those the frame was drawn with, in radians. `read_choice` is 0 when the frame is taken to be drawn from the latest read, and 1 for the previous. The last two are the measures the warp turns the frame by, in radians a count, and zero on an axis the model does not trust.
- `turn,reflex_frame_id,ticks,aim,read_x,read_y,aim_x,aim_y,heading,pitch,gated` is the turn a frame was warped by. It holds the time the turn was taken, the time the mouse was read for, the counts at the frame's read, where the mouse was placed, and the turn in radians. `gated` is 1 when the gate thread took the turn.
- `repeat` rows have the same fields as `turn`. Match each extra update to the first turn by its Reflex frame ID. Each turn is relative to the original camera.

The frame on screen shows its camera plus its turn. For a steady pan, fit a straight line through that sum against the turn's time. What the line leaves is how unevenly the pan steps from frame to frame.

### The late camera

The CS thread records the warp before the GPU has drawn the frame, so the mouse keeps moving for several milliseconds before the warp runs. With `rtx.frameWarp.lateCamera` on, the mouse is read when the GPU reaches the warp instead.

1. `RtxFrameWarp::apply` records the copies of the back buffer and the UI alpha pass. It then submits the command list with a signal of the "inputs ready" timeline semaphore to a new value, N.
2. The NGX evaluation and the copy back go into the next command list, which waits for the gate semaphore to reach N. The evaluation's matrix buffer is 128 bytes of host-visible memory, one of a ring of four. A barrier from host writes to compute reads makes the gate thread's write visible.
3. `RtxFrameWarpGate` runs a thread that waits for "inputs ready" to reach N, reads the mouse and turns the camera. It writes the turn into the buffer through `publishCameras`, then signals the gate from the host, and the GPU runs the warp. The thread runs at high priority, because the GPU idles at the gate until it wakes.
4. When the GPU has not reached the warp 100 ms after the gate thread started waiting for it, the watchdog writes the camera as it stands and opens the gate, so a stalled frame cannot hold the GPU. NVIDIA's own integration opens its gate after the same time without a camera. When Remix shuts down, the thread opens every gate still pending.

If the next matrix buffer is still in use by the GPU, Remix skips the late camera and extra updates for that frame. Without the late camera, the CS thread knows the turn when it records the warp. It records the turn's write into a buffer of its own, ahead of the warp, through the same `publishCameras`. The runtime reads the turn from a buffer either way, so both give the same picture for the same turn.

In Mirror's Edge at 62 fps, the late camera took 1.5 ms off the mean latency, compared with reading the mouse when the frame is recorded. It left the GPU idle for about 0.1 ms a frame.

### Pacing extra presentations

The first present follows the usual path. After a successful warp on the previous game frame, the D3D9 presenter checks for time to show another view. It waits for the current present to be submitted before acquiring another swap chain image. Each update uses a different matrix buffer with the original color, depth, UI alpha, first person mask and overlay response. The present blit or HDR encode reads the new output directly, keeping the game's back buffer intact. Only the first presentation advances frame history, processes menu input and sends Reflex markers.

The gate thread times each additional read from the first sample. The interval between the two latest game mouse reads must be 14 to 18 ms. The schedule divides that interval, capped at 16.67 ms, into equal steps. At two updates, the last sample aims to leave 1 ms before the next game read. At three or four, the last sample may overlap the first 2 ms of the next tick's CPU work. A late first sample shortens the spacing. The presenter skips extra work if the remaining budget is too short. A turn that exceeds the 20° limit on a later sample holds the last valid turn.

### The unrendered areas

A turn brings into view what the game never drew. That is whatever lay outside the drawn frame, and whatever the first person meshes hid while "Keep First Person Meshes Still" holds them in place. The runtime fills each such pixel with the drawn frame's own pixel at that place, a step NVIDIA calls inpainting. It also dithers that fill into the picture beside those areas, which softens the seam. At 3840x2160, a pixel right beside an area is filled about five times in six, and that share falls to none about 50 pixels away.

The runtime moves the drawn frame's pixels whole, without blending them. Along an edge the picture moves away from, it can also leave pixels of the screen's outermost column or row without a source, sometimes hundreds in a row. It fills those and dithers beside them in the same way.

Version 310.7.0.0 of the runtime has no parameter that turns the fill off, and it draws its dither afresh on every run: two runs with the same inputs fill different pixels beside the same areas. With `rtx.frameWarp.debugShowUnrendered` on, Remix therefore has the runtime mark its own fill, and paints that white:

1. After the frame, the runtime warps a second picture, the marker, by the same turn and with the same depth, UI alpha and first person mask. The marker stands in for both the HUD-less color and the back buffer. `frame_warp_marker.comp.slang` draws it once for each back buffer size, with every pixel colored by its own place: the low 12 bits of its x and of its y, spread over three 8-bit channels. A pixel of the warped marker therefore tells which pixel the runtime put there. The second run repeats the frame's `Latewarp.FrameID`.
2. `frame_warp_unrendered.comp.slang` then runs on the warped frame. It reads the turn the warp ran with, M, from the warp's own matrix buffer. M takes a pixel to the place it came from in the drawn frame. The turn keeps the camera's position, so that place is the same at any depth, and the pass needs no depth.
3. A pixel that came from outside the drawn frame is painted white. So is a pixel that came from a place the first person mask covers.
4. Elsewhere, a marker pixel that kept its own place is one the runtime filled, and the frame's pixel there is painted white. This is the white dither, which is the runtime's own draw of it for the marker.
5. The frame's own dither falls on other pixels. Such a pixel equals the drawn frame's pixel at its place, and the pass replaces it with the HUD-less color of the pixel that the marker shows the runtime warps there.
6. A pixel the turn moved by less than 2 pixels is left as it is, because the runtime could have taken it from its own place without filling it. The runtime's source for a pixel lies within 2 pixels of where M puts it: 1.65 pixels at most on a turn of 40°, and half a pixel on turns under a degree. A marker pixel from further off is ignored.
7. The UI and the first person meshes are left as they are.
8. Overlays drawn after the HUD-less copy go back over the result, so a white area behind the scope's ring stays black.

The runtime's second run and the pass take GPU time only while the option is on.

### PC latency

PC latency tools time a frame from its simulation to its display through PCL Stats markers, which Remix sends with each frame's Reflex frame ID. A warped frame shows a camera built later than its simulation. Remix sends three sets of late warp markers with that ID for the first view only.

1. Camera constructed, when the gate thread reads the mouse and builds the camera the frame shows.
2. Late warp submit start and end, around opening the gate, which releases the warp to the GPU.
3. Late warp present start and end, around the frame's present.

Without the late camera, the camera constructed and late warp submit markers come from the CS thread, around recording the warp. The markers go to PCL Stats only, through `RtxReflex::setLateWarpMarker`, because the driver's Vulkan Reflex markers have no late warp. Their values come from NVIDIA's newer PCL Stats header, which the one in `external/reflex` predates.

The PresentMon in FrameView SDK 2.0, which the NVIDIA app's overlay uses, reads only the late warp present markers. It ties them to a DXGI present made on the thread that sent them, and measures that frame from the simulation start of the frame they name, which then replaces the frame's PC latency. Remix presents through Vulkan, so its frames are not counted. Layering on DXGI does not change that. With the Vulkan/OpenGL present method set to Prefer layered on DXGI Swapchain for `NvRemixBridge.exe`, and its flags set to Treat DXVK as Native in NVIDIA Profile Inspector, PresentMon still saw Remix's presents as Other, and latency rose by 1.5 to 3 ms. Naming a newer frame would not help at a 62 fps cap either, because the next frame's simulation starts about 10 ms after Frame Warp reads the mouse.

### NVIDIA's SDK

NVIDIA has not published an SDK for Frame Warp yet. Streamline 2.14.16, which is public, already has the feature, `kFeatureLatewarp`, and the call that hands it cameras: `slReflexSetCameraData` takes a frame's `sl::ReflexCameraData`, which holds the camera to turn to and the camera the frame was drawn with. NVIDIA describes its integration as warping each finished frame to the camera the game has already worked out for the next frame, from the latest input.

Remix follows the same interface, so moving to the SDK changes how Remix calls the runtime and keeps the rest:

- The runtime's inputs become Streamline's tagged resources and constants: the HUD-less color, the back buffer, the UI alpha, the depth and the no-warp mask, with the jitter and the depth's direction.
- `publishCameras` is where `slReflexSetCameraData` takes the cameras, for the frame after the warped one. `frameWarp::CameraData` already holds them in its order, and Streamline works out M from them itself.
- Remix's gate semaphore gives way to the SDK's own way of holding the warp until its camera arrives. The "inputs ready" signal stays, because it tells Remix when to read the mouse.

How the camera is found stays Remix's own: the mouse model, and the read of the mouse as the GPU reaches the warp. A game running through Remix does not work out the next frame's camera for Frame Warp, so Remix takes it from the mouse.
