# Late input in Mirror's Edge

Late input gives the game more time to pick up key presses, releases and mouse clicks before its next simulation tick. It can make the first step of a strafe, a jump or a punch feel more immediate. For quicker camera turns, use [Frame Warp](FrameWarp.md). You can use either feature on its own or both together.

## What to expect

Suppose you press jump just after the game finishes checking for input. The game then waits for its frame cap, and your press misses the next tick. Late input keeps checking through most of that wait, so the jump can start **one tick earlier**. If you press jump before the usual check, the timing stays the same.

One tick lasts about 16 ms at 62 FPS and 8 ms at 120 FPS. The average gain depends on when you press the button and how much time the game spends waiting for its cap. Expect little benefit if the game struggles to reach its cap. An external limiter can also move the wait to a different part of the frame.

Movement speed and animation speed stay the same. The game can pick up releases earlier too, which can change the timing of short taps and precise moves.

## Automatic detection

Late input runs automatically in `MirrorsEdge.exe` with the updated 32-bit bridge. There is no in-game control and you can leave `bridge.conf` alone. If you previously set `client.lateInputFps` to a number, remove that line and restart the game to use automatic detection.

The bridge measures the game's tick rate and checks for spare time after input collection. It follows steady rates from 60 to 240 FPS. If you change the cap during play, it pauses the extra input checks while the game settles at the new rate.

Raising the cap can take a few seconds longer with late input enabled. UE3 uses recent frame times to decide how quickly it can run. It counts the extra time spent collecting input as part of that work. Lowering the cap takes effect as usual.

The bridge leaves the game's cap alone. For example, if the game runs at 62 FPS on a 240 Hz display with four [camera updates per frame](FrameWarp.md#more-camera-updates-at-62-fps), late input follows the 62 game ticks per second.

## Optional overrides

Edit `Binaries\.trex\bridge.conf` and restart the game to change the mode. Create the file if needed. Leave `client.hookMessagePump` at its usual value.

| Setting | Effect |
|---|---|
| `client.lateInputFps = auto` | Follow the game rate. This is the default when the setting is absent. |
| `client.lateInputFps = 0` | Disable late input. |
| `client.lateInputFps = 62` | Only extend input collection near 62 FPS. Use any whole number from 60 to 240 to specify another rate. |

The environment variable `REMIX_LATE_INPUT_FPS` accepts the same values and overrides the file for the game process.

## Checking the effect

In automatic mode, look for a line such as `Late input detected a game rate of 62 FPS.` in `bridge32.log`. The bridge logs a new rate when it detects a change. A fixed override logs the requested rate at startup.

Compare the same action several times with the option off and on, keeping the cap and graphics settings the same. Try starting a strafe from rest or tapping crouch with the camera still. Mouse turns use a separate input path, so turning the camera won't tell you whether late input is working.

## How it works

UE3 collects Windows messages near the end of its game loop. It defers keyboard and mouse-button events until the next tick. The engine waits for its frame cap between collecting those messages and using them. It reads mouse motion separately via DirectInput, after that wait.

DirectInput can return a single mouse event per call. The bridge groups successive calls no more than 1 ms apart and uses the first call of each batch as a timing reference. For a fixed rate, eight successive intervals must fall within 0.4 ms of the requested period.

Automatic detection compares two groups of eight intervals with the extra wait off. Their averages must agree within 0.04 ms, with at least 2 ms between the last empty message check and the next mouse read on each tick. This helps distinguish the game's frame cap from a steady rendering bottleneck. The bridge observes timing alone, so it cannot identify which limiter is responsible for a wait.

Once active, the bridge suspends the wait if an interval differs from the detected period by more than 0.4 ms or the time left after the last message check falls below 0.5 ms. It also checks the average over 32 ticks to catch small changes in the cap. It measures any new rate with the extra wait off.

When the engine's unfiltered `PeekMessage` loop runs out of messages, the bridge waits for new messages or a high-resolution timer. It lets Windows combine mouse moves during the wait. On each wake, including timer expiry, the bridge retries the original call so UE3 still translates and dispatches messages in order. The timer expires 1.5 ms before the next expected read, leaving time for UE3 to finish the loop and enforce its cap.

Only the foreground game's window thread can wait. The bridge skips the wait while the Remix UI has input, during recursive calls to `PeekMessage` and while handling a message sent synchronously from another thread. Checks that filter messages or leave them in the queue pass through. A missing high-resolution timer or an expired deadline also leaves the game free to proceed.
