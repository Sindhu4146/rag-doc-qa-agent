# Test Results Summary - Simple RAG Document Q&A Agent

Verified live on Google Colab using the real pipeline: `all-MiniLM-L6-v2` embeddings,
FAISS similarity search, and Groq's `llama-3.3-70b-versatile` for generation. All 10
questions in `questions.json` were run end-to-end, plus one ad-hoc question typed live.

## Results (10/10 executed without error)

| # | Question | Expected source | Retrieved top source | Answer correct? |
|---|---|---|---|---|
| 1 | How many days of paid leave are employees entitled to per year? | company_handbook.txt | company_handbook.txt (0.437) | [OK] "18 days per calendar year" |
| 2 | How long is the probation period for new hires? | company_handbook.txt | company_handbook.txt (0.44) | [OK] "6 months from date of joining" |
| 3 | Who is eligible to apply for remote work? | remote_work_policy.txt | remote_work_policy.txt (0.564) | [OK] Correctly required 6-month probation completion |
| 4 | What are the core communication hours for remote employees? | remote_work_policy.txt | remote_work_policy.txt (0.676) | [OK] Correct hours cited |
| 5 | Can employees paste client source code into any AI tool they like? | ai_usage_guidelines.txt | ai_usage_guidelines.txt | [OK] Correctly said no, approval required |
| 6 | Reporting deadline for a lost laptop vs. an AI data-handling violation - same? | remote_work_policy.txt + ai_usage_guidelines.txt | both docs retrieved (0.555, 0.44, 0.407, 0.374) | [OK] Correctly synthesized both sources, both use 24-hour deadlines |
| 7 | What is the company's policy on employee stock options? | none - should decline | low-similarity chunks (0.19-0.3) | [OK] Correctly declined: *"I don't have enough information..."* |
| 8 | Summarize obligations after discovering an AI usage violation | ai_usage_guidelines.txt | ai_usage_guidelines.txt (0.598) | [OK] Correct summary |
| 9 | Is a fully remote arrangement possible, and who approves it? | remote_work_policy.txt | remote_work_policy.txt (0.516) | [OK] Correctly named Director-level sign-off |
| 10 | What training is mandatory for new employees regarding AI tools? | ai_usage_guidelines.txt | ai_usage_guidelines.txt (0.655) | [OK] Correct: 2-hour session, first month |

**Ad-hoc live question** ("How many remote work days per week are allowed?") also answered
correctly (2 days/week, manager approval) with the right excerpt shown - confirming the
interactive path (not just the pre-scripted test set) works.

## Key things this demonstrates

- **Citations are accurate**, not just present - every answer's [Source N] tags traced back
  to the document that actually contained the fact.
- **Cross-document synthesis works** (Q6) - the retriever pulled relevant chunks from two
  different files and the model combined them coherently.
- **Refusal behavior works** (Q7) - the agent didn't hallucinate an answer for a question
  outside its document set, despite some non-zero similarity noise.
- **Similarity scores are in a sane range** (0.19 for irrelevant content up to 0.68 for
  strong direct matches), showing the embedding model is doing real semantic discrimination,
  not just keyword overlap.

## Known limitation observed during testing

Q7's similarity scores (up to 0.3) weren't negligible even though the model correctly
declined - this relies on the LLM's instruction-following rather than a hard retrieval
cutoff. A stricter version would add a similarity threshold (e.g., skip generation
entirely if max score < 0.35) as a belt-and-suspenders guard against hallucination on
edge-case queries. Not implemented in this version due to the 24-hour time budget.
