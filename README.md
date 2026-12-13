# distill-trace

Someone queried your model's prediction API and trained their own copy on the answers.
You cannot stop that from the outputs alone. This project is about the next question:
can you show afterwards that a suspect model was distilled from yours?

Work in progress. The plan:

- **watermark**: a keyed wrapper for the API that answers a small, secret share of queries
  with a chosen wrong label, so a distilled copy inherits a signature
- **fingerprint**: checks that need no preparation, based on what a student inherits from
  its teacher (its mistakes, its confusions)
- **verify**: a hypothesis test against independently trained models, written up as an
  evidence report

Course project for AI Security and Ethics, Beijing Institute of Technology (Fall 2026).
