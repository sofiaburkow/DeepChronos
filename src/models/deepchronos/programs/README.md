# The logic programs of DeepChronos

One `.pl` file per logic, in one folder per dataset, scenario and logic:

```
programs/
  ait/                    dataset
    all_scenarios/        scenario: the rules are the same for all of them today
      temp/               logic T:   the phase follows from the phases already seen
      temp_context/       logic T+R: the flow must also fit the rule of the phase
  darpa/
    all_scenarios/
      temp/
      temp_context/
```

To give a scenario its own rules, copy the file to a folder with its name (for example `ait/fox/temp/`): it is then
used instead of the one in `all_scenarios/`.

The files of a folder differ in the logic settings ([docs/history_settings.md](../../../../docs/history_settings.md)
explains them):

| File | `--data_history` | `--logic_leak` | `--logic_phase_by` | `--logic_signs` | Datasets |
|---|---|---|---|---|---|
| `paper.pl` | `label` | `first` | `rules` | | both |
| `history.pl` | another one | `first` | `rules` | | both |
| `history_by-signs-v1.pl` | another one | `first` | `signs` | `v1` | AIT |
| `history_by-lstm.pl` | another one | `first` | `lstm` | | both |
| `history_leak-anytime.pl` | another one | `anytime` | `rules` | | AIT |
| `history_leak-anytime_by-signs-v1.pl` | another one | `anytime` | `signs` | `v1` | AIT |
| `history_leak-anytime_by-lstm.pl` | another one | `anytime` | `lstm` | | AIT |
| `history_leak-anytime_by-signs-v2.pl`, `..._by-signs-v2-adds.pl` | another one | `anytime` | `signs` | `v2`, `v2-adds` | AIT, only `temp/` |
| `history_leak-anytime_by-lstm-v2.pl` | another one | `anytime` | `lstm` | `v2` | AIT, only `temp/` |
| `history_by-signs-v2.pl`, `history_by-signs-v2-adds.pl` | another one | | `signs` | `v2`, `v2-adds` | DARPA, only `temp/` |
| `history_by-lstm-v2.pl` | another one | | `lstm` | `v2` | DARPA, only `temp/` |

The signs `v2` ([docs/sharper_rules.md](../../../../docs/sharper_rules.md)) take the place of the paper's rules, so
their programs are only in `temp/`: those of `temp_context/` add the paper's rules.

`address`, `linked` and `network` share a file: they change the flags that the logic receives, not the logic.

**To add a logic**: write it in [rules.py](../rules.py) and in a `.pl` file here. The tests check that the two give
the same answers on every flow, and that no file is missing (`tests/test_history_settings.py`).
