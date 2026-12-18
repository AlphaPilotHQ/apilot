# Contributing

## Reporting data problems

If a value is wrong or missing, [open an issue](https://github.com/AlphaPilotHQ/apilot/issues/new/choose) with the table, the symbol, the date, the value you got and the value you expected, with a link to the source if you have one. Fixes to published data are listed in [DATA_CHANGELOG.md](DATA_CHANGELOG.md).

## Code

```bash
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
pip install -e ".[test]"
python -m pytest tests
```

apilot is developed in AlphaPilot's private monorepo and synced here on every merge. Pull requests are welcome: we apply them there, and the change comes back here with the next sync.
