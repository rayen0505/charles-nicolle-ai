# CHARLES NICOLLE

**AI Radiology Assistant** is an independent local workshop project built with Streamlit, SQLite, MedGemma, and LangChain. Use fictional patient details and synthetic or appropriately de-identified chest X-rays. Generated findings and comparisons are unverified drafts requiring physician review.

## Run the app

Start local Ollama with `medgemma1.5:latest` and `nomic-embed-text` available, then run `uv run streamlit run app.py --server.address 127.0.0.1`. Select a patient, then choose a workflow mode.

The sidebar opens one section at a time and keeps the active patient available across sections. To create an examination, upload the X-ray and enter its date in **AI Workflow → Analysis only**, then approve the report. **Patient History** contains saved reports and date controls. **Ask AI (RAG)** answers questions from that patient's approved reports.

## Review workflow

- **Analysis only** runs MedGemma on the current X-ray and skips history and comparison.
- **Automatic comparison** starts from a saved current examination and uses the most recent readable X-ray from a strictly earlier examination for the same patient. When eligible prior records share a date, the highest examination ID is considered first as a record-order tie-breaker.
- **Manual comparison** lets the physician select a current and a strictly earlier examination from the same patient's saved, readable X-rays. The images appear side by side before the workflow runs.

Both comparison modes require readable X-rays from different examination dates. The current examination picker includes only examinations with an eligible earlier image. Both modes retrieve relevant earlier approved reports with LangChain and FAISS. **Workflow steps** shows which nodes executed or were skipped across reruns.

The draft keeps image findings, historical excerpts, comparison, and uncertainty in separate sections. The graph pauses for review. **Approve and save workflow report** saves the displayed text, including any physician edits. In Analysis only, approval saves one examination. In comparison modes, approval records the review in the workflow checkpoint and displays it in AI Workflow. **Reject workflow draft** ends the run without approving a report. A retried save for the same upload returns the original saved examination.

New examinations default to today's date. Use **Save examination date** in Patient History to correct a date and preserve the report and image. A date change clears the patient's current workflow in that session so it can be rerun with the updated chronology. **Delete Patient** requires confirmation and removes the selected patient's examinations and session state. Shared X-rays remain available to other examination records.

Checkpoint data lives in the private local `data/workflow/` directory. Checkpoints contain report text and image references. Uploaded image bytes are staged separately and removed when Streamlit finishes the run. Each Streamlit session keeps its per-patient workflow IDs across reruns. A new browser session has no way to discover those IDs, even though the SQLite checkpoints remain on disk.

## Workshop and tests

Open [`notebooks/05_langgraph.ipynb`](notebooks/05_langgraph.ipynb) to work through the graph one step at a time. Its examples use synthetic data and mock Ollama calls.

Run `uv run python -m unittest discover -s tests -v` to exercise the workflows with temporary databases and mocked Ollama calls.
