**Yes—this can work as an optical measurement of amplitude. Deliberately using partial-cycle exposures is a useful way to preserve the information we need.**

At fixed mean Z, the intensity varies approximately as

\[
I(t)=C+B\cos\!\left[\phi_0+\frac{4\pi n}{\lambda}A\,q(2\pi ft+\theta)\right].
\]

Here \(A\) is the stage’s peak displacement, \(q\) is the assumed motion waveform, and the camera averages this expression over each exposure. With recorded intensities and known timing, we can **fit amplitude along with the unknown background, fringe contrast and phase**.

A full-cycle exposure makes every frame average the same trajectory. The remaining constant intensity generally cannot distinguish amplitude from those other unknowns. Shorter exposures reveal the changing shape.

I checked a synthetic example: fitting two partial-exposure recordings recovered **210.5 nm peak-to-peak from simulated 211 nm triangular motion**, despite added noise. That establishes feasibility under the assumed model; it doesn’t establish accuracy on your setup.

When you return, I suggest this calibration:

1. **Hold generator frequency, voltage amplitude and mean Z fixed.** Record an immobilised rod, background subtraction off, retaining all four polarisation channels.
2. Start with **roughly 0.1 ms exposure**, if there is enough light. Set FPS slightly below the drive frequency—for example, about **818 FPS for an 828 Hz drive**. Successive frames then sample progressively different parts of the oscillation.
3. Repeat at **another exposure, such as 0.3 ms, and another frame rate**. Fit all recordings together, accounting for exposure averaging.
4. Compare **triangular and sinusoidal motion models**, then test whether the fitted motion predicts the observed full-cycle cancellation.

This also corrects my earlier advice: **more than 1700 FPS isn’t essential for this approach.** We can reconstruct a repeatable oscillation from samples collected across many cycles.

There are two practical limits:

- **A single fixed Z can give an ambiguous fit**, especially with weak modulation. Multiple polarisation channels help; a second mean-Z position would provide an additional check if needed.
- **Timing needs better recording.** The [current backend](/Users/dapingxu/Documents/Workspace/polarcam/src/polarcam/live/backend/ids_backend.py:871) timestamps frame arrival at the computer. We should capture camera timestamps and frame IDs, verify their meaning for your model, and account for generator drift. [IDS timestamp documentation](https://en.ids-imaging.com/manuals/ids-peak/ids-peak-user-manual/2.16.0/en/basics-camera-timestamp.html)

The useful result would be an amplitude estimate **with uncertainty and a waveform-fit check**, giving us a quantitative basis for the next adjustment.