# gen-AI-assignment-win-26-27
Repository for 'Engineering with Generative AI' assignments.

## Assignment 1 · Detecting scientific conflicts

From the repository root, install the Groq Python SDK and run the script
with Python 3.10 or later.

```powershell
python -m pip install -r assignment-1/requirements.txt
python assignment-1/run.py
```

The script reads `GROQ_API_KEY` from the environment or prompts for it
without echoing it in an interactive terminal. Keep the key out of Git.

Each run compares five prompts. The direct zero-shot and structured
comparison prompts are the baselines. The evidence-first prompt and the
decision-rules prompt with worked examples and the classification-check
prompt are exploratory follow-ups
developed after reviewing the initial results.
All five use the same abstract pairs from `assignment-1/abstracts.json`
and the same Groq model (`openai/gpt-oss-20b`, as in Exercise 1), with temperature
set to zero. The Bloom abstract comes from the July 2013 draft in the repository.
The Mueller and Oppenheimer abstract comes from the original article after the
corrigendum in its PDF. Responses can vary across runs.

The script writes 15 JSON files to a timestamped folder under
`assignment-1/outputs/`. Each contains `conflicting_claim`, `conflict_type`, and
`explanation`. Compare each response with its file in `assignment-1/gold-labels/`
and score the explanation manually from 1 to 5.
