# Contributing

Thank you for your interest. Issues and pull requests are welcome.

## Where help is most useful

- Evaluation on licensed datasets that include children, with ethics approval
- Bias evaluation across age, skin tone and sex
- Better separation of sad and angry
- Android support

## Before you open a pull request

```bash
.venv/bin/python model/smoke_test.py
cd app && flutter analyze && flutter test
```

## Rules

- **Never commit images or videos of people**, datasets or trained weights.
- Report only numbers you measured, and say how: data, split, phone, OS and
  build mode.
- Do not evaluate on the test actors to choose between designs.
- Use only data whose license allows it, and name the source.
