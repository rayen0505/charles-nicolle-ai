"""Exercise the graph against temporary SQLite, local FAISS, and synthetic inputs."""

from contextlib import closing
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langgraph.types import Command
from PIL import Image
from streamlit.testing.v1 import AppTest

import database
import medgemma
import rag
import workflow


def synthetic_png(level):
    with BytesIO() as output:
        Image.new("L", (16, 16), color=level).save(output, format="PNG")
        return output.getvalue()


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class WorkflowTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(database, "DB_PATH", Path(temp) / "examinations.sqlite3"))
        database.init_db()
        self.patient = database.add_patient("Fictional patient", 42)
        self.other_patient = database.add_patient("Another fictional patient", 50)
        self.current_image = synthetic_png(180)
        self.prior_image = synthetic_png(80)
        self.analysis = self.enterContext(patch.object(medgemma, "analyze_xray", return_value="Possible opacity."))
        self.comparison = self.enterContext(patch.object(medgemma, "compare_xrays", return_value="Subtle change is uncertain."))
        self.embeddings = self.enterContext(patch.object(rag, "OllamaEmbeddings", return_value=FakeEmbeddings()))

    def stage(self, *, image=None):
        thread_id = uuid4().hex
        workflow.stage_upload(thread_id, self.current_image if image is None else image)
        return {"configurable": {"thread_id": thread_id}}

    def begin(self, *, config=None, **overrides):
        config = config or self.stage()
        inputs = {"patient_id": self.patient, "current_examination_date": "2026-02-01", **overrides}
        with workflow.open_workflow() as graph:
            graph.invoke(inputs, config, durability="sync")
            return config, graph.get_state(config)

    def review(self, config, decision):
        # Opening a new connection proves the pause is persisted independently of the graph object.
        with workflow.open_workflow() as graph:
            request, = graph.get_state(config).interrupts
            graph.invoke(Command(resume={request.id: decision}), config, durability="sync")
            return graph.get_state(config)

    def prior(self, *, image=None, day=date(2026, 1, 1), status="approved", patient=None, text="Historical finding."):
        return database.save_examination(
            self.patient if patient is None else patient,
            text, status, examination_date=day, image_bytes=image,
        )

    def test_automatic_rejects_one_image_before_model_calls(self):
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        _, failed = self.begin(current_examination_id=current)
        self.assertEqual(failed.values["error"]["message"], workflow.COMPARISON_REQUIREMENT)
        self.assertFalse(failed.next)
        self.analysis.assert_not_called()
        self.embeddings.assert_not_called()
        self.comparison.assert_not_called()

    def test_comparison_retrieves_approved_history_with_no_image(self):
        prior = self.prior()
        self.prior(image=self.prior_image, status="draft", day=date(2026, 1, 2))
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        _, pending = self.begin(current_examination_id=current)
        self.assertEqual(pending.values["source_report_ids"], [prior])
        self.assertEqual(pending.values["historical_context"][0]["date"], "2026-01-01")
        self.assertIn(f"[Report {prior}]", pending.values["draft_report"])
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)

    def test_history_with_two_images_uses_older_first_and_excludes_current(self):
        prior = self.prior(image=self.prior_image)
        current = self.prior(image=self.current_image, day=date(2026, 2, 1), text="Selected current report.")
        _, pending = self.begin(current_examination_id=current)
        self.assertEqual(pending.values["source_report_ids"], [prior])
        self.analysis.assert_called_once_with(self.current_image)
        self.assertNotIn("Selected current report", pending.values["draft_report"])
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)
        self.assertIn("Subtle change is uncertain.", pending.values["draft_report"])

    def test_prior_images_use_date_first_and_highest_id_for_an_earlier_date_tie(self):
        same_day = self.prior(image=self.prior_image, day=date(2026, 2, 1), text="Same-day report.")
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        winning_image = synthetic_png(120)
        older_tie = self.prior(image=self.prior_image)
        winning = self.prior(image=winning_image)
        oldest = self.prior(image=self.prior_image, day=date(2025, 12, 31))
        _, pending = self.begin(current_examination_id=current)
        state = pending.values
        self.assertEqual([report["report_id"] for report in state["previous_reports"]], [winning, older_tie, oldest])
        self.assertNotIn(same_day, state["source_report_ids"])
        self.assertEqual(state["previous_image_report"]["report_id"], winning)
        self.comparison.assert_called_once_with(winning_image, self.current_image)

    def test_same_day_records_do_not_trigger_workflow_retrieval_or_comparison(self):
        self.prior(image=self.prior_image, day=date(2026, 2, 1))
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        _, pending = self.begin(current_examination_id=current)
        self.assertEqual(pending.values["error"]["message"], workflow.COMPARISON_REQUIREMENT)
        self.embeddings.assert_not_called()
        self.comparison.assert_not_called()

    def test_analysis_only_skips_history_even_when_available(self):
        self.prior(image=self.prior_image)
        _, pending = self.begin(mode="analysis_only")
        self.assertTrue(pending.interrupts)
        self.assertNotIn("previous_reports", pending.values)
        self.assertIn("Analysis only mode", pending.values["draft_report"])
        self.embeddings.assert_not_called()
        self.comparison.assert_not_called()

    def test_automatic_comparison_can_use_an_image_without_an_approved_report(self):
        self.prior(image=self.prior_image, status="draft", text="Unapproved findings.")
        self.prior(image=self.current_image, day=date(2026, 1, 20), status="draft")
        newest = database.get_patient_history(self.patient)[0]
        (database.DB_PATH.parent / newest["image_path"]).unlink()
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        _, pending = self.begin(mode="automatic", current_examination_id=current)
        self.assertEqual(pending.values["previous_reports"], [])
        self.assertNotIn("Unapproved findings", pending.values["draft_report"])
        self.embeddings.assert_not_called()
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)

    def test_manual_selection_rejects_another_patient_or_equal_date(self):
        foreign = self.prior(image=self.prior_image, patient=self.other_patient)
        equal_date = self.prior(image=self.prior_image, day=date(2026, 2, 1))
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        for invalid in (foreign, equal_date):
            _, failed = self.begin(mode="manual", current_examination_id=current, manual_examination_id=invalid)
            self.assertEqual(failed.values["error"]["stage"], "validate_input")
        self.analysis.assert_not_called()
        self.comparison.assert_not_called()

    def test_comparison_requires_saved_current_and_readable_prior_images(self):
        earlier = self.prior(image=self.prior_image)
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        for mode in ("automatic", "manual"):
            _, failed = self.begin(mode=mode, manual_examination_id=earlier)
            self.assertIn("saved current examination", failed.values["error"]["message"])
        path = next(row["image_path"] for row in database.get_patient_history(self.patient) if row["id"] == earlier)
        (database.DB_PATH.parent / path).unlink()
        _, failed = self.begin(mode="manual", current_examination_id=current, manual_examination_id=earlier)
        self.assertIn("no longer readable", failed.values["error"]["message"])
        self.analysis.assert_not_called()
        self.comparison.assert_not_called()

    def test_manual_stops_if_prior_image_disappears_during_analysis(self):
        prior = self.prior(image=self.prior_image)
        row, = database.get_patient_history(self.patient)

        def analyze(_image):
            (database.DB_PATH.parent / row["image_path"]).unlink()
            return "Synthetic findings."

        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        self.analysis.side_effect = analyze
        _, failed = self.begin(mode="manual", current_examination_id=current, manual_examination_id=prior)
        self.assertEqual(failed.values["error"]["stage"], "check_history")
        self.assertFalse(failed.interrupts)
        self.comparison.assert_not_called()

    def test_manual_streamlit_uses_selected_prior_image_and_previews_both(self):
        first = self.prior(image=self.prior_image, day=date(2025, 12, 1))
        latest = self.prior(image=synthetic_png(120))
        day = date(2026, 2, 1)
        current = self.prior(image=self.current_image, day=day)
        self.prior(image=self.current_image, day=date(2026, 2, 2))
        self.prior(day=date(2026, 1, 20))
        missing = self.prior(image=self.current_image, day=date(2026, 1, 21))
        corrupt = self.prior(image=self.current_image, day=date(2026, 1, 22))
        deleted = self.prior(image=self.current_image, day=date(2026, 1, 23))
        paths = {row["id"]: row["image_path"] for row in database.get_patient_history(self.patient)}
        (database.DB_PATH.parent / paths[missing]).unlink()
        (database.DB_PATH.parent / paths[corrupt]).write_bytes(b"invalid image")
        with closing(sqlite3.connect(database.DB_PATH)) as connection, connection:
            connection.execute("DELETE FROM examinations WHERE id = ?", (deleted,))
        foreign = self.prior(image=self.prior_image, patient=self.other_patient)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.radio(key=f"workflow_mode_{self.patient}").set_value("manual").run()
        self.assertFalse(app.file_uploader)
        self.assertEqual(app.selectbox(key=f"workflow_image_{self.patient}").label, "Current examination")
        self.assertEqual(app.selectbox(key=f"workflow_prior_{self.patient}").label, "Previous examination")
        app.selectbox(key=f"workflow_image_{self.patient}").select(current).run()
        picker = app.selectbox(key=f"workflow_prior_{self.patient}")
        self.assertEqual([label.split("#")[-1] for label in picker.options], [str(latest), str(first)])
        self.assertNotIn(str(foreign), [label.split("#")[-1] for label in picker.options])
        picker.select(first).run()
        captions = [image.proto.imgs[0].caption for image in app.get("image")]
        self.assertEqual(captions, ["Earlier X-ray", "Current X-ray"])
        next(widget for widget in app.button if widget.label == "Start AI workflow").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)
        draft = next(widget.value for widget in app.text_area if widget.label == "Workflow draft report")
        self.assertIn(f"Prior image from examination #{first}", draft)
        self.assertIn(f"[Report {latest}]", draft)
        comparison = next(panel for panel in app.expander if panel.label == "Workflow comparison")
        self.assertEqual(
            [image.proto.imgs[0].caption for image in comparison.get("image")],
            ["Earlier X-ray", "Current X-ray"],
        )

    def test_date_edit_preserves_report_and_image_and_rejects_future_dates(self):
        exam = self.prior(image=self.current_image, text="Original report.")
        original, = database.get_patient_history(self.patient)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.radio(key="section").set_value("Patient History").run()
        history = next(panel for panel in app.expander if f"Examination #{exam}" in panel.label)
        history.date_input[0].set_value(date(2025, 12, 5))
        history.button[0].click().run()
        self.assertFalse(app.exception)
        updated, = database.get_patient_history(self.patient)
        self.assertEqual(updated["date"], "2025-12-05")
        self.assertEqual(updated["report"], original["report"])
        self.assertEqual(updated["status"], original["status"])
        self.assertEqual(updated["image_path"], original["image_path"])
        self.assertEqual(database.read_xray(updated["image_path"]), self.current_image)
        self.assertFalse(database.update_examination_date(self.other_patient, exam, date.today()))
        tomorrow = date.today() + timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "future"):
            database.update_examination_date(self.patient, exam, tomorrow)
        with self.assertRaisesRegex(ValueError, "future"):
            database.save_examination(self.patient, "Future report.", examination_date=tomorrow)
        _, failed = self.begin(current_examination_date=tomorrow.isoformat())
        self.assertIn("future", failed.values["error"]["message"])
        today = database.save_examination(self.patient, "Today's report.")
        self.assertEqual(database.get_patient_history(self.patient)[0]["id"], today)
        self.assertEqual(database.get_patient_history(self.patient)[0]["date"], date.today().isoformat())

    def test_confirmed_patient_deletion_preserves_shared_image_and_other_session_state(self):
        shared_exam = self.prior(image=self.prior_image)
        self.prior(image=self.current_image, day=date(2025, 12, 1))
        shared, private = database.get_patient_history(self.patient)
        self.assertEqual(shared["id"], shared_exam)
        database.save_examination(self.other_patient, "Unrelated report.", image_path=shared["image_path"])
        self.assertTrue(database.patient_exists(self.patient))
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.radio(key="section").set_value("Patients").run()
        thread = self.stage()["configurable"]["thread_id"]
        app.session_state[f"ai_workflow_thread_{self.patient}"] = thread
        app.session_state[f"ai_workflow_thread_{self.other_patient}"] = "unrelated"
        app.button(key=f"delete_patient_{self.patient}").click().run()
        self.assertTrue(database.patient_exists(self.patient))
        next(widget for widget in app.button if widget.label == "Cancel deletion").click().run()
        self.assertTrue(database.patient_exists(self.patient))
        app.button(key=f"delete_patient_{self.patient}").click().run()
        next(widget for widget in app.button if widget.label == "Confirm patient deletion").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(database.patient_exists(self.patient))
        self.assertEqual(database.get_patient_history(self.patient), [])
        self.assertEqual(app.session_state[f"ai_workflow_thread_{self.other_patient}"], "unrelated")
        self.assertNotIn(f"ai_workflow_thread_{self.patient}", app.session_state)
        self.assertEqual(list((database.DB_PATH.parent / "workflow").glob("*.upload")), [])
        self.assertEqual(database.read_xray(shared["image_path"]), self.prior_image)
        self.assertFalse((database.DB_PATH.parent / private["image_path"]).exists())
        self.assertEqual(database.get_patient_history(self.other_patient)[0]["report"], "Unrelated report.")
        database.delete_patient(self.other_patient)
        self.assertFalse((database.DB_PATH.parent / shared["image_path"]).exists())
        self.assertGreater(database.add_patient("New fictional patient", 40), self.other_patient)

    def test_explicit_approval_saves_once_after_repeated_resume_or_save(self):
        config, pending = self.begin()
        finished = self.review(config, {"action": "approve"})
        thread_id = config["configurable"]["thread_id"]
        workflow.remove_upload(thread_id)
        saved_id = finished.values["saved_examination_id"]
        request, = pending.interrupts
        with workflow.open_workflow() as graph:
            replay = graph.invoke(Command(resume={request.id: {"action": "approve"}}), config, durability="sync")
            self.assertEqual(replay["saved_examination_id"], saved_id)
        self.assertEqual(workflow.save_approved_report(finished.values, config), {"saved_examination_id": saved_id})
        saved, = database.get_patient_history(self.patient, approved_only=True)
        self.assertEqual(saved["id"], saved_id)
        self.assertEqual(saved["report"], pending.values["draft_report"])
        self.assertEqual(database.read_xray(saved["image_path"]), self.current_image)
        self.analysis.assert_called_once()

    def test_edited_approval_saves_physician_text(self):
        config, _ = self.begin()
        self.review(config, {"action": "edit_and_approve", "report": " Physician-edited workshop report. "})
        saved, = database.get_patient_history(self.patient, approved_only=True)
        self.assertEqual(saved["report"], "Physician-edited workshop report.")

    def test_approval_from_saved_image_preserves_original_examination(self):
        current = self.prior(image=self.current_image, status="draft", text="Original draft.")
        self.prior(image=self.prior_image, day=date(2025, 12, 1))
        original = [dict(row) for row in database.get_patient_history(self.patient)]
        config, pending = self.begin(current_examination_id=current)
        decision = {"action": "edit_and_approve", "report": "Approved comparison."}
        finished = self.review(config, decision)
        self.assertEqual(finished.values["reviewed_examination_id"], current)
        self.assertEqual(finished.values["physician_feedback"], decision)
        with workflow.open_workflow() as graph:
            request, = pending.interrupts
            replay = graph.invoke(Command(resume={request.id: decision}), config, durability="sync")
            self.assertEqual(replay["reviewed_examination_id"], current)
        self.assertEqual([dict(row) for row in database.get_patient_history(self.patient)], original)
        self.assertEqual(len(list((database.DB_PATH.parent / "xrays").iterdir())), 2)

    def test_rejection_never_saves(self):
        config, _ = self.begin()
        finished = self.review(config, {"action": "reject"})
        self.assertEqual(finished.values["approval_status"], "rejected")
        self.assertFalse(finished.next)
        self.assertEqual(database.get_patient_history(self.patient), [])

    def test_invalid_review_can_be_corrected(self):
        config, _ = self.begin()
        retry = self.review(config, {"action": "edit_and_approve", "report": "  "})
        self.assertTrue(retry.interrupts)
        self.assertEqual(retry.values["approval_status"], "pending")
        self.assertEqual(database.get_patient_history(self.patient), [])
        self.review(config, {"action": "approve"})
        self.assertEqual(len(database.get_patient_history(self.patient, approved_only=True)), 1)

    def test_rejects_invalid_patient_missing_image_and_corrupt_image(self):
        _, invalid_patient = self.begin(patient_id=999)
        missing_config = {"configurable": {"thread_id": uuid4().hex}}
        _, missing_image = self.begin(config=missing_config)
        _, corrupt_image = self.begin(config=self.stage(image=b"invalid"))
        for snapshot in (invalid_patient, missing_image, corrupt_image):
            self.assertEqual(snapshot.values["error"]["stage"], "validate_input")
            self.assertFalse(snapshot.next)
        self.analysis.assert_not_called()

    def test_ollama_outage_stops_before_review_and_can_start_again(self):
        self.analysis.side_effect = ConnectionError("Synthetic outage")
        _, failed = self.begin()
        self.assertEqual(failed.values["error"]["stage"], "analyze_xray")
        self.assertIn("Ollama", failed.values["error"]["message"])
        self.assertFalse(failed.interrupts)
        self.assertEqual(database.get_patient_history(self.patient), [])
        self.analysis.side_effect = None
        _, restarted = self.begin()
        self.assertTrue(restarted.interrupts)

    def test_history_scopes_to_patient_approval_and_chronology(self):
        prior = self.prior(text="Same patient approved excerpt.")
        other = self.prior(patient=self.other_patient, image=self.prior_image, text="Other patient.")
        self.prior(status="draft", text="Unapproved draft.", image=self.prior_image)
        self.prior(day=date(2026, 3, 1), image=self.prior_image, text="Future report.")
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        _, pending = self.begin(current_examination_id=current)
        self.assertEqual(pending.values["source_report_ids"], [prior])
        for excluded in ("Other patient.", "Unapproved draft.", "Future report."):
            self.assertNotIn(excluded, pending.values["draft_report"])
        _, invalid = self.begin(current_examination_id=other)
        self.assertEqual(invalid.values["error"]["stage"], "validate_input")
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)

    def test_retry_keeps_first_saved_examination_and_image(self):
        thread_id = uuid4().hex
        exam_id = database.save_examination(
            self.patient, "First approved report", "approved", workflow_id=thread_id, image_bytes=self.current_image,
        )
        retry_id = database.save_examination(
            self.patient, "Retry should not replace report", "approved", workflow_id=thread_id,
            image_bytes=self.prior_image,
        )
        self.assertEqual(retry_id, exam_id)
        saved, = database.get_patient_history(self.patient)
        self.assertEqual(saved["report"], "First approved report")
        self.assertEqual(len(list((database.DB_PATH.parent / "xrays").iterdir())), 1)

    def test_legacy_examination_migration_preserves_approved_report(self):
        with patch.object(database, "DB_PATH", database.DB_PATH.with_name("legacy.sqlite3")):
            with closing(sqlite3.connect(database.DB_PATH)) as connection, connection:
                connection.executescript("""
                    CREATE TABLE patients (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
                    CREATE TABLE examinations (id INTEGER PRIMARY KEY, patient_id INTEGER,
                        date TEXT, report TEXT, status TEXT, image_path TEXT);
                    INSERT INTO patients VALUES (1, 'Fictional previous patient', 42);
                    INSERT INTO examinations VALUES (1, 1, '2026-01-01', 'Legacy report', 'approved', NULL);
                """)
            database.init_db()
            database.init_db()
            legacy, = database.get_patient_history(1, approved_only=True)
            self.assertEqual(legacy["report"], "Legacy report")
            self.assertIsNone(legacy["image_path"])

    def test_streamlit_resumes_correct_patient_and_saves_edits(self):
        self.prior(patient=self.other_patient, image=self.prior_image)
        other_exam = self.prior(patient=self.other_patient, image=self.current_image, day=date(2026, 2, 1))
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        def button(label):
            return next(widget for widget in app.button if widget.label == label)

        def draft_box():
            return next(widget for widget in app.text_area if widget.label == "Workflow draft report")

        def step_statuses():
            panel = next(item for item in app.expander if item.label == "Workflow steps")
            return [item.value for item in panel.text]

        app.radio(key=f"workflow_mode_{self.patient}").set_value("analysis_only").run()
        uploader = next(widget for widget in app.file_uploader if widget.label == "Upload workflow X-ray")
        uploader.set_value(("synthetic.png", self.current_image, "image/png"))
        next(widget for widget in app.date_input if widget.label == "Workflow examination date").set_value(date(2026, 2, 1)).run()
        button("Start AI workflow").click().run()
        first_draft = draft_box().value
        self.assertIn("Possible opacity.", first_draft)
        self.assertEqual(database.get_patient_history(self.patient), [])
        self.assertIn("Analyzing the current X-ray · Executed", step_statuses())
        self.assertIn("Retrieving relevant report excerpts · Skipped · Analysis only mode", step_statuses())
        self.assertIn("Comparing prior and current X-rays · Skipped · Analysis only mode", step_statuses())

        app.radio(key="section").set_value("Patient History").run()
        self.assertFalse(app.text_area)
        app.radio(key="section").set_value("AI Workflow").run()
        self.assertEqual(draft_box().value, first_draft)

        app.selectbox(key="selected_patient").select(self.other_patient).run()
        self.assertEqual(app.radio(key=f"workflow_mode_{self.other_patient}").value, "automatic")
        self.assertFalse(app.file_uploader)
        self.assertEqual(app.selectbox(key=f"workflow_image_{self.other_patient}").label, "Current examination")
        app.selectbox(key=f"workflow_image_{self.other_patient}").select(other_exam).run()
        button("Start AI workflow").click().run()
        button("Reject workflow draft").click().run()
        self.assertEqual(len(database.get_patient_history(self.other_patient)), 2)
        self.assertIn("Workflow draft rejected.", " ".join(item.value for item in app.info))
        self.assertIn("Saving the approved report · Skipped · Physician rejected the draft", step_statuses())

        app.selectbox(key="selected_patient").select(self.patient).run()
        self.assertEqual(draft_box().value, first_draft)
        self.assertIn("Waiting for physician review · Awaiting decision", step_statuses())
        draft_box().set_value("Reviewed workshop draft.")
        button("Approve and save workflow report").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Approved report saved", app.success[0].value)
        app.run()
        self.assertIn("Saving the approved report · Executed", step_statuses())
        saved, = database.get_patient_history(self.patient, approved_only=True)
        self.assertEqual(saved["report"], "Reviewed workshop draft.")
        self.assertEqual(database.read_xray(saved["image_path"]), self.current_image)
        self.assertEqual(list((database.DB_PATH.parent / "workflow").glob("*.upload")), [])

    def test_sidebar_navigation_without_new_examination(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        self.assertEqual([item.value for item in app.title], ["AI Workflow"])
        self.assertFalse(any("New Examination" in option for option in app.radio(key="section").options))
        for section in ("Patients", "Patient History", "Ask AI (RAG)"):
            app.radio(key="section").set_value(section).run()
            self.assertEqual([item.value for item in app.title], [section])
            self.assertFalse(any(button.label == "Start AI workflow" for button in app.button))

    def test_new_patient_workflow_saves_an_exam_then_uses_it_for_manual_comparison(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()

        def button(label):
            return next(item for item in app.button if item.label == label)

        app.radio(key="section").set_value("Patients").run()
        app.text_input[0].set_value("Fictional intake patient")
        app.number_input[0].set_value(36)
        button("Add patient").click().run()
        patient_id = app.selectbox(key="selected_patient").value
        self.assertNotIn(patient_id, (self.patient, self.other_patient))
        self.assertEqual(app.success[0].value, "Patient added.")

        day = date(2026, 1, 1)
        app.radio(key="section").set_value("AI Workflow").run()
        app.radio(key=f"workflow_mode_{patient_id}").set_value("analysis_only").run()
        app.file_uploader(key=f"workflow_upload_{patient_id}").set_value(("prior.png", self.prior_image, "image/png"))
        app.date_input(key=f"workflow_date_{patient_id}").set_value(day).run()
        button("Start AI workflow").click().run()
        self.assertEqual(database.get_patient_history(patient_id), [])
        button("Approve and save workflow report").click().run()
        app.run()
        saved, = database.get_patient_history(patient_id)
        self.assertIn("Possible opacity.", saved["report"])
        self.assertEqual((saved["date"], saved["status"]), (day.isoformat(), "approved"))
        self.assertEqual(database.read_xray(saved["image_path"]), self.prior_image)

        button("Start another workflow").click().run()
        app.radio(key=f"workflow_mode_{patient_id}").set_value("analysis_only").run()
        app.file_uploader(key=f"workflow_upload_{patient_id}").set_value(("current.png", self.current_image, "image/png"))
        app.date_input(key=f"workflow_date_{patient_id}").set_value(date(2026, 2, 1)).run()
        button("Start AI workflow").click().run()
        button("Approve and save workflow report").click().run()
        current, _ = database.get_patient_history(patient_id)
        original = [dict(row) for row in database.get_patient_history(patient_id)]

        button("Start another workflow").click().run()
        app.radio(key=f"workflow_mode_{patient_id}").set_value("manual").run()
        app.selectbox(key=f"workflow_image_{patient_id}").select(current["id"]).run()
        app.selectbox(key=f"workflow_prior_{patient_id}").select(saved["id"]).run()
        app.selectbox(key="selected_patient").select(self.other_patient).run()
        self.assertEqual(app.radio(key=f"workflow_mode_{self.other_patient}").options, ["Analysis only"])
        self.assertTrue(button("Start AI workflow").disabled)
        self.assertTrue(app.file_uploader)
        self.assertTrue(any(item.value == workflow.COMPARISON_REQUIREMENT for item in app.info))

        app.selectbox(key="selected_patient").select(patient_id).run()
        app.radio(key=f"workflow_mode_{patient_id}").set_value("manual").run()
        self.assertIsNone(app.selectbox(key=f"workflow_image_{patient_id}").value)
        self.assertIsNone(app.selectbox(key=f"workflow_prior_{patient_id}").value)
        app.selectbox(key=f"workflow_image_{patient_id}").select(current["id"]).run()
        app.selectbox(key=f"workflow_prior_{patient_id}").select(saved["id"]).run()
        button("Start AI workflow").click().run()
        self.assertFalse(app.exception)
        self.comparison.assert_called_once_with(self.prior_image, self.current_image)
        button("Approve and save workflow report").click().run()
        self.assertTrue(any("Comparison review saved" in message.value for message in app.success))
        self.assertEqual([dict(row) for row in database.get_patient_history(patient_id)], original)

    def test_comparison_availability_tracks_distinct_dates_and_patient_switches(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        modes = lambda patient: app.radio(key=f"workflow_mode_{patient}")
        for count in range(3):
            self.assertEqual(modes(self.patient).options, ["Analysis only"])
            self.assertTrue(any(item.value == workflow.COMPARISON_REQUIREMENT for item in app.info))
            self.assertTrue(app.file_uploader)
            if count < 2:
                self.prior(image=self.prior_image)
                app.run()
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        self.prior(image=self.prior_image, patient=self.other_patient)
        other_current = self.prior(image=self.current_image, patient=self.other_patient, day=date(2026, 3, 1))
        app.run()
        self.assertEqual(modes(self.patient).options, list(workflow.MODES.values()))
        modes(self.patient).set_value("automatic").run()
        picker = app.selectbox(key=f"workflow_image_{self.patient}")
        self.assertEqual(picker.options, [f"2026-02-01 · Examination #{current}"])
        picker.select(current).run()
        app.selectbox(key="selected_patient").select(self.other_patient).run()
        modes(self.other_patient).set_value("automatic").run()
        self.assertEqual(app.selectbox(key=f"workflow_image_{self.other_patient}").options,
                         [f"2026-03-01 · Examination #{other_current}"])
        app.selectbox(key="selected_patient").select(self.patient).run()
        modes(self.patient).set_value("automatic").run()
        self.assertIsNone(app.selectbox(key=f"workflow_image_{self.patient}").value)

    def test_comparison_revalidates_current_image_before_model_call(self):
        self.prior(image=self.prior_image)
        current = self.prior(image=self.current_image, day=date(2026, 2, 1))
        row = database.get_patient_history(self.patient)[0]
        retrieve = rag.retrieve_report_excerpts

        def remove_after_retrieval(documents, question):
            result = retrieve(documents, question)
            (database.DB_PATH.parent / row["image_path"]).unlink()
            return result

        with patch.object(rag, "retrieve_report_excerpts", side_effect=remove_after_retrieval):
            _, failed = self.begin(current_examination_id=current)
        self.assertEqual(failed.values["error"]["stage"], "compare_examinations")
        self.comparison.assert_not_called()
