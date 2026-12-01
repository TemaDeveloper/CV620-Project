# Team memory (read this first)

Our shared notes live in `docs/memory/`. They're for the three of us and for
any AI tool we use. Pull before you start, and update the notes in the same PR
as your work.

| File | What's in it | How to edit |
|---|---|---|
| [`docs/memory/facts.md`](docs/memory/facts.md) | Deadline, team, course files, rubric | Fix it when a fact changes |
| [`docs/memory/decisions.md`](docs/memory/decisions.md) | What we decided and why | Add a dated entry at the top. Don't rewrite old ones |
| [`docs/memory/status.md`](docs/memory/status.md) | Who's doing what, what's left | Tick boxes, add your name |
| [`docs/memory/gotchas.md`](docs/memory/gotchas.md) | Errors we hit and the fix | Add one when something takes you over 15 minutes |

`course/` has the instructor's files from Blackboard. Don't edit them.

## Rules for AI tools in this repo

1. Read the four memory files before any real work.
2. Check `facts.md` before stating a fact. If it isn't there, say you're not sure.
3. When you finish a task, update `status.md`, and add to `decisions.md` or
   `gotchas.md` if you decided or learned something.
4. Never upgrade `python-socketio` or `python-engineio`.
5. Train the final model only with `requirements.txt` (the course setup).
6. Each of us commits our own work under our own name. The rubric grades
   each person's commits.
