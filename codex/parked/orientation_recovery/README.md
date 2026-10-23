# Earlier orientation-recovery interface

Parked on 23 October 2026. This is the broader earlier interface, including input
handling and correction options. The current guide package uses the simpler
four-intensity, measured-mask implementation in
[Signal Processing Guide](../../../docs/guides/Signal%20Processing%20Guide).
The normal GUI and current notebooks do not import this parked interface.

Retained files:

- [recover_orientation.py](recover_orientation.py): implementation and usage details.
- [test_orientation_script.py](test_orientation_script.py): synthetic regression checks.

To inspect its options or run its checks, use the configured repository
environment from the repository root:

```powershell
.\.venv\Scripts\python.exe codex/parked/orientation_recovery/recover_orientation.py --help
.\.venv\Scripts\python.exe -m unittest discover -s codex/parked/orientation_recovery -p test_orientation_script.py -v
```

These checks do not validate calibration for a particular experiment.
