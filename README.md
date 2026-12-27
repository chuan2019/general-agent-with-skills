# General agent with skills

The code for the article
[Build Skills, Not Specialized Agents](https://chuan2019.github.io/posts/build-skills-not-specialized-agents/): one small review agent on Amazon Bedrock, and three
skills that teach it what to review. All sample data is fictional.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

Without AWS, playing back scripted model turns:

```bash
python -m agent samples/expenses "Review these expense claims." --replay tests/replays/expenses.json
```

With Bedrock: copy `env.example` to `.env.local`, fill in the three values, and leave out `--replay`.
Your AWS profile needs access to a model that supports tool use. `.env.local` is git-ignored.

To add a subject, add a folder under `skills/`. The agent needs no change.
